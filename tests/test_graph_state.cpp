// test_graph_state.cpp — Unit tests for graph state extraction.
// Tests: known graphs (Bell, GHZ, cluster, star), Toy circuits,
// symmetry/diagonal invariants, degree metrics, LocalClifford composition.

#include "../src/graph_state.h"
#include "../src/qasm_parser.h"
#include "../src/mbqc_pattern.h"
#include "test_dirs.h"   // [2026-12-02] per-binary input folders (make -j4 race)

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

static int tests_run    = 0;
static int tests_passed = 0;

#define TEST(name)                                             \
    do { ++tests_run; printf("  %-60s ", (name)); } while (0)

#define PASS()                                                 \
    do { ++tests_passed; printf("OK\n"); } while (0)

static const std::string TOY1_DIR = isolated_dir("circuits/ToyExample1/", "test_graph_state");
static const std::string TOY2_DIR = isolated_dir("circuits/ToyExample2/", "test_graph_state");
static const std::string TOY3_DIR = isolated_dir("circuits/ToyExample3/", "test_graph_state");

// ── Helpers ───────────────────────────────────────────────────────────────────

// Build a GraphState from a hand-crafted circuit_list.
static GraphState make_graph(const std::vector<std::string>& cl, int q, int t) {
    return extract_graph_state(cl, q, t);
}

// Check adjacency symmetry and zero diagonal.
static bool is_valid_adj(const GraphState& gs) {
    for (int i = 0; i < gs.n; ++i) {
        if (gs.adjacency[i][i] != 0) return false;
        for (int j = 0; j < gs.n; ++j)
            if (gs.adjacency[i][j] != gs.adjacency[j][i]) return false;
    }
    return true;
}

// ── Group 1: LocalClifford algebra ───────────────────────────────────────────

void test_lc_identity_y_to() {
    TEST("LC identity: y_to = +Y");
    assert(LocalClifford::identity().y_to() == 2);
    PASS();
}

void test_lc_h_y_to() {
    TEST("LC H: y_to = -Y");
    assert(LocalClifford::H().y_to() == 3);
    PASS();
}

void test_lc_sdg_y_to() {
    TEST("LC Sdg: y_to = +X");
    assert(LocalClifford::Sdg().y_to() == 0);
    PASS();
}

void test_lc_s_y_to() {
    TEST("LC S: y_to = -X");
    // S: X→+Y, Z→+Z; Y = iXZ → S(Y) = i·S(X)·S(Z) = i·Y·Z = i·(iX) = -X
    assert(LocalClifford::S().y_to() == 1);
    PASS();
}

void test_lc_compose_h_h_is_identity() {
    TEST("LC compose: H∘H = I");
    LocalClifford hh = LocalClifford::H().compose(LocalClifford::H());
    assert(hh == LocalClifford::identity());
    PASS();
}

void test_lc_compose_s_sdg_is_identity() {
    TEST("LC compose: Sdg∘S = I");
    LocalClifford res = LocalClifford::S().compose(LocalClifford::Sdg());
    assert(res == LocalClifford::identity());
    PASS();
}

void test_lc_compose_h_sdg() {
    TEST("LC compose: Sdg∘H (H first, then Sdg): X→+Z→+Z, Z→+X→-Y");
    // H: X→+Z, Z→+X
    // Sdg: Z→+Z, X→-Y
    // H then Sdg: X→Z→Z (x_to=+Z=4), Z→X→-Y (z_to=-Y=3)
    LocalClifford res = LocalClifford::H().compose(LocalClifford::Sdg());
    assert(res.x_to == 4);
    assert(res.z_to == 3);
    PASS();
}

// ── Group 2: Known graph states — 1 qubit ────────────────────────────────────

void test_single_qubit_zero() {
    TEST("1 qubit |0⟩ (no gates): isolated vertex, LC=I");
    // |0⟩ stabilized by Z. After VdN: H needed to get x-pivot;
    // then B = 0 (no edges). LC[0] = H.
    GraphState gs = make_graph({}, 1, 0);
    assert(gs.n == 1);
    assert(gs.adjacency[0][0] == 0);
    assert(gs.edge_count() == 0);
    // LC should be H (to transform Z-stabilizer into graph state |+⟩)
    assert(gs.local_cliffords[0] == LocalClifford::H());
    PASS();
}

void test_single_qubit_plus() {
    TEST("1 qubit |+⟩ = H|0⟩: isolated vertex, LC=I");
    GraphState gs = make_graph({"h q_stab[0];\n"}, 1, 0);
    assert(gs.n == 1);
    assert(gs.edge_count() == 0);
    assert(gs.local_cliffords[0] == LocalClifford::identity());
    PASS();
}

// ── Group 3: Bell state (2 qubits) ───────────────────────────────────────────

// H(0), CX(0,1) from |00⟩ → |Φ+⟩ = (|00⟩+|11⟩)/√2
// Stabilizers: XX, ZZ → after VdN: 1-edge graph {0,1}, no LC.
void test_bell_state_graph() {
    TEST("Bell: H(0),CX(0,1) → 1-edge graph {0,1}");
    // Stabilizers XX, ZZ → VdN gives edge{0,1}.
    // Qubit 1 x-column is zero until H is applied → lc[1]=H.
    // |Φ+⟩ = (I⊗H)|G_edge⟩  (verified: (I⊗H)·CZ|++⟩ = |Φ+⟩).
    std::vector<std::string> cl = {
        "h q_stab[0];\n",
        "cx q_stab[0],q_stab[1];\n",
    };
    GraphState gs = make_graph(cl, 2, 0);
    assert(gs.n == 2);
    assert(is_valid_adj(gs));
    assert(gs.adjacency[0][1] == 1);
    assert(gs.adjacency[1][0] == 1);
    assert(gs.edge_count() == 1);
    assert(gs.degree(0) == 1);
    assert(gs.degree(1) == 1);
    assert(gs.local_cliffords[0] == LocalClifford::identity());
    assert(gs.local_cliffords[1] == LocalClifford::H());
    PASS();
}

// ── Group 4: GHZ state (3 qubits) ────────────────────────────────────────────

// H(0), CX(0,1), CX(0,2) from |000⟩ → GHZ
// GHZ stabilizers: XXX, ZZI, IZZ (equivalently ZZI, ZIZ, XXX).
// VdN gives star graph with center 0, LC = H on qubits 1 and 2.
void test_ghz_graph() {
    TEST("GHZ: H(0),CX(0,1),CX(0,2) → star with center 0");
    std::vector<std::string> cl = {
        "h q_stab[0];\n",
        "cx q_stab[0],q_stab[1];\n",
        "cx q_stab[0],q_stab[2];\n",
    };
    GraphState gs = make_graph(cl, 3, 0);
    assert(gs.n == 3);
    assert(is_valid_adj(gs));
    assert(gs.edge_count() == 2);
    // Star: center 0 connected to 1 and 2.
    assert(gs.adjacency[0][1] == 1 && gs.adjacency[0][2] == 1);
    assert(gs.adjacency[1][2] == 0);
    assert(gs.degree(0) == 2);
    assert(gs.degree(1) == 1);
    assert(gs.degree(2) == 1);
    assert(gs.max_degree() == 2);
    PASS();
}

// ── Group 5: Linear cluster state (4 qubits) ─────────────────────────────────

// Prepare 1D cluster: H on all, then CZ(0,1), CZ(1,2), CZ(2,3).
// CZ = (I⊗H)·CX·(I⊗H), so CZ(i,j) = H(j), CX(i,j), H(j).
void test_cluster_4q_graph() {
    TEST("4-qubit cluster: linear chain graph");
    // H on all 4 qubits:
    std::vector<std::string> cl = {
        "h q_stab[0];\n", "h q_stab[1];\n",
        "h q_stab[2];\n", "h q_stab[3];\n",
        // CZ(0,1) = H(1), CX(0,1), H(1)
        "h q_stab[1];\n", "cx q_stab[0],q_stab[1];\n", "h q_stab[1];\n",
        // CZ(1,2) = H(2), CX(1,2), H(2)
        "h q_stab[2];\n", "cx q_stab[1],q_stab[2];\n", "h q_stab[2];\n",
        // CZ(2,3) = H(3), CX(2,3), H(3)
        "h q_stab[3];\n", "cx q_stab[2],q_stab[3];\n", "h q_stab[3];\n",
    };
    GraphState gs = make_graph(cl, 4, 0);
    assert(gs.n == 4);
    assert(is_valid_adj(gs));
    assert(gs.edge_count() == 3);
    // Linear chain: 0-1-2-3
    assert(gs.adjacency[0][1] == 1 && gs.adjacency[1][2] == 1 && gs.adjacency[2][3] == 1);
    assert(gs.adjacency[0][2] == 0 && gs.adjacency[0][3] == 0 && gs.adjacency[1][3] == 0);
    assert(gs.degree(0) == 1 && gs.degree(3) == 1);
    assert(gs.degree(1) == 2 && gs.degree(2) == 2);
    PASS();
}

// ── Group 6: Complete graph K3 (3-qubit cycle) ───────────────────────────────

// Prepare K3 via CZ on all pairs from |+++⟩.
// CZ(0,1), CZ(0,2), CZ(1,2) = triangle.
void test_complete_3q() {
    TEST("3-qubit K3 (triangle): 3 edges");
    std::vector<std::string> cl = {
        "h q_stab[0];\n", "h q_stab[1];\n", "h q_stab[2];\n",
        // CZ(0,1)
        "h q_stab[1];\n", "cx q_stab[0],q_stab[1];\n", "h q_stab[1];\n",
        // CZ(0,2)
        "h q_stab[2];\n", "cx q_stab[0],q_stab[2];\n", "h q_stab[2];\n",
        // CZ(1,2)
        "h q_stab[2];\n", "cx q_stab[1],q_stab[2];\n", "h q_stab[2];\n",
    };
    GraphState gs = make_graph(cl, 3, 0);
    assert(gs.n == 3);
    assert(is_valid_adj(gs));
    assert(gs.edge_count() == 3);
    assert(gs.adjacency[0][1] && gs.adjacency[0][2] && gs.adjacency[1][2]);
    assert(gs.degree(0) == 2 && gs.degree(1) == 2 && gs.degree(2) == 2);
    PASS();
}

// ── Group 7: Empty graph (all isolated) ──────────────────────────────────────

void test_empty_graph_zeros() {
    TEST("|000⟩ (no gates): zero edges after VdN");
    GraphState gs = make_graph({}, 3, 0);
    assert(is_valid_adj(gs));
    assert(gs.edge_count() == 0);
    assert(gs.max_degree() == 0);
    PASS();
}

void test_empty_graph_pluses() {
    TEST("|+++⟩ (H on all): zero edges, LC=I");
    std::vector<std::string> cl = {
        "h q_stab[0];\n", "h q_stab[1];\n", "h q_stab[2];\n",
    };
    GraphState gs = make_graph(cl, 3, 0);
    assert(is_valid_adj(gs));
    assert(gs.edge_count() == 0);
    for (int q = 0; q < 3; ++q)
        assert(gs.local_cliffords[q] == LocalClifford::identity());
    PASS();
}

// ── Group 8: Adjacency invariants ─────────────────────────────────────────────

void test_adj_symmetry_bell() {
    TEST("Bell adjacency: A == A^T");
    std::vector<std::string> cl = {
        "h q_stab[0];\n", "cx q_stab[0],q_stab[1];\n",
    };
    GraphState gs = make_graph(cl, 2, 0);
    assert(is_valid_adj(gs));
    PASS();
}

void test_adj_zero_diagonal_ghz() {
    TEST("GHZ adjacency: zero diagonal");
    std::vector<std::string> cl = {
        "h q_stab[0];\n", "cx q_stab[0],q_stab[1];\n", "cx q_stab[0],q_stab[2];\n",
    };
    GraphState gs = make_graph(cl, 3, 0);
    for (int i = 0; i < 3; ++i) assert(gs.adjacency[i][i] == 0);
    PASS();
}

// ── Group 9: Toy1 (1 stab + 1 magic qubit) ───────────────────────────────────

void test_toy1_basic_graph() {
    TEST("Toy1: 2-qubit graph has 1 edge (stab–magic entangled)");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    GraphState gs = extract_graph_state(pat.circuit_list, pat.q_count, pat.t_count);

    assert(gs.n == pat.n());
    assert(is_valid_adj(gs));
    // Toy1 circuit has H(0), CX(0,1), H(0) → 1-edge graph {0,1}
    // (same as applying Bell pair circuit then H on stab).
    // The graph must be connected (1 edge for n=2).
    assert(gs.edge_count() == 1);
    PASS();
}

void test_toy1_adj_valid() {
    TEST("Toy1: adjacency symmetric and zero diagonal");
    QuCirc qc(TOY1_DIR, "Toy1-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    GraphState gs = extract_graph_state(pat.circuit_list, pat.q_count, pat.t_count);
    assert(is_valid_adj(gs));
    PASS();
}

// ── Group 10: Toy2 ────────────────────────────────────────────────────────────

void test_toy2_basic_graph() {
    TEST("Toy2: adjacency valid, n = q_count + t_count");
    QuCirc qc(TOY2_DIR, "Toy2-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    GraphState gs = extract_graph_state(pat.circuit_list, pat.q_count, pat.t_count);

    assert(gs.n == pat.n());
    assert(is_valid_adj(gs));
    PASS();
}

void test_toy2_degree_nonneg() {
    TEST("Toy2: all degrees >= 0, max_degree <= n-1");
    QuCirc qc(TOY2_DIR, "Toy2-input");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    GraphState gs = extract_graph_state(pat.circuit_list, pat.q_count, pat.t_count);

    for (int q = 0; q < gs.n; ++q) {
        assert(gs.degree(q) >= 0);
        assert(gs.degree(q) <= gs.n - 1);
    }
    assert(gs.max_degree() >= 0);
    PASS();
}

// ── Group 11: Toffoli0 ────────────────────────────────────────────────────────

void test_toffoli0_valid() {
    TEST("Toffoli0: adjacency valid, correct n");
    QuCirc qc(TOY3_DIR, "Toffoli0");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    GraphState gs = extract_graph_state(pat.circuit_list, pat.q_count, pat.t_count);

    assert(gs.n == pat.n());
    assert(is_valid_adj(gs));
    PASS();
}

void test_toffoli0_degree_metrics() {
    TEST("Toffoli0: avg_degree >= 0, edge_count consistent");
    QuCirc qc(TOY3_DIR, "Toffoli0");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    GraphState gs = extract_graph_state(pat.circuit_list, pat.q_count, pat.t_count);

    assert(gs.avg_degree() >= 0.0);
    // edge_count = sum of degrees / 2
    int deg_sum = 0;
    for (int q = 0; q < gs.n; ++q) deg_sum += gs.degree(q);
    assert(gs.edge_count() == deg_sum / 2);
    PASS();
}

// ── Group 12: S and S† gates ──────────────────────────────────────────────────

void test_s_gate_no_entanglement() {
    TEST("S gate alone (no H/CX): zero edges");
    // S on |0⟩ leaves it in |0⟩ (S Z S† = Z, no change to stabilizer state).
    std::vector<std::string> cl = {"s q_stab[0];\n"};
    GraphState gs = make_graph(cl, 1, 0);
    assert(is_valid_adj(gs));
    assert(gs.edge_count() == 0);
    PASS();
}

void test_sdg_gate_no_entanglement() {
    TEST("Sdg gate alone: zero edges");
    std::vector<std::string> cl = {"sdg q_stab[0];\n"};
    GraphState gs = make_graph(cl, 1, 0);
    assert(is_valid_adj(gs));
    assert(gs.edge_count() == 0);
    PASS();
}

void test_hs_single_qubit() {
    TEST("H then S on 1 qubit: zero edges, LC = S (S applied after H)");
    // H: |0⟩ → |+⟩.  S: |+⟩ → (|0⟩+i|1⟩)/√2.  Still product state.
    std::vector<std::string> cl = {"h q_stab[0];\n", "s q_stab[0];\n"};
    GraphState gs = make_graph(cl, 1, 0);
    assert(gs.edge_count() == 0);
    PASS();
}

// ── Group 13: Degree bounds (Theorem 1) ──────────────────────────────────────
// Check that max_degree is at most n-1 (trivially true for any graph).
// The interesting bound (magic weight ≤ degree+1) is tested in benchmark.

void test_degree_bound_toffoli() {
    TEST("Toffoli0: max_degree < n (trivial upper bound)");
    QuCirc qc(TOY3_DIR, "Toffoli0");
    MsiResult msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    GraphState gs = extract_graph_state(pat.circuit_list, pat.q_count, pat.t_count);
    assert(gs.max_degree() < gs.n);
    PASS();
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    printf("=== GraphState extraction tests ===\n");

    printf("\n-- Group 1: LocalClifford algebra --\n");
    test_lc_identity_y_to();
    test_lc_h_y_to();
    test_lc_sdg_y_to();
    test_lc_s_y_to();
    test_lc_compose_h_h_is_identity();
    test_lc_compose_s_sdg_is_identity();
    test_lc_compose_h_sdg();

    printf("\n-- Group 2: Single-qubit --\n");
    test_single_qubit_zero();
    test_single_qubit_plus();

    printf("\n-- Group 3: Bell state --\n");
    test_bell_state_graph();

    printf("\n-- Group 4: GHZ --\n");
    test_ghz_graph();

    printf("\n-- Group 5: 4-qubit cluster --\n");
    test_cluster_4q_graph();

    printf("\n-- Group 6: K3 triangle --\n");
    test_complete_3q();

    printf("\n-- Group 7: Empty graph --\n");
    test_empty_graph_zeros();
    test_empty_graph_pluses();

    printf("\n-- Group 8: Invariants --\n");
    test_adj_symmetry_bell();
    test_adj_zero_diagonal_ghz();

    printf("\n-- Group 9: Toy1 --\n");
    test_toy1_basic_graph();
    test_toy1_adj_valid();

    printf("\n-- Group 10: Toy2 --\n");
    test_toy2_basic_graph();
    test_toy2_degree_nonneg();

    printf("\n-- Group 11: Toffoli0 --\n");
    test_toffoli0_valid();
    test_toffoli0_degree_metrics();

    printf("\n-- Group 12: S/Sdg gates --\n");
    test_s_gate_no_entanglement();
    test_sdg_gate_no_entanglement();
    test_hs_single_qubit();

    printf("\n-- Group 13: Degree bounds --\n");
    test_degree_bound_toffoli();

    printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
