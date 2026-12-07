// graph_state.cpp — Van den Nest graph state extraction.
// [OPT FORK] Part of PBC_cpp_opt.

#include "graph_state.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ── LocalClifford ─────────────────────────────────────────────────────────────

// Pauli type encoding: 0=X, 1=Y, 2=Z (two bits from the 6-value index).
// Sign encoding: bit 0 of index (0=+, 1=-).

// Product table for two anticommuting single-qubit Paulis P_a * P_b:
//   type: product_type[ta][tb]  (ta != tb)
//   i-power: product_pow_i[ta][tb]  (the product = i^k * P_result)
// Diagonal entries are I (not used for anticommuting pairs).
static const uint8_t kProductType[3][3] = {
    {9, 2, 1},  // X*X=I, X*Y=Z, X*Z=Y
    {2, 9, 0},  // Y*X=Z, Y*Y=I, Y*Z=X
    {1, 0, 9},  // Z*X=Y, Z*Y=X, Z*Z=I
};
static const int kProductPowI[3][3] = {
    {0,  1, 3},  // X*Y=iZ, X*Z=-iY
    {3,  0, 1},  // Y*X=-iZ, Y*Z=iX
    {1,  3, 0},  // Z*X=iY, Z*Y=-iX
};

uint8_t LocalClifford::y_to() const {
    // Y = iXZ  =>  U(Y) = i * U(X) * U(Z)
    // U(X) = ±P_x  (type tx = x_to>>1, sign sgn_x = x_to&1)
    // U(Z) = ±P_z  (type tz = z_to>>1, sign sgn_z = z_to&1)
    // U(Y) = i * (-1)^{sgn_x+sgn_z} * (i^k * P_result)
    //       = i^{1+k} * (-1)^{sgn_x+sgn_z} * P_result
    // total power of i = (1 + k + 2*((sgn_x+sgn_z)%2)) % 4
    // For a valid Clifford this is 0 (positive) or 2 (negative).
    uint8_t tx = x_to >> 1, sgn_x = x_to & 1;
    uint8_t tz = z_to >> 1, sgn_z = z_to & 1;
    assert(tx != tz);  // X and Z images must be of different type
    uint8_t ty = kProductType[tx][tz];
    int k      = kProductPowI[tx][tz];
    int pow_i  = (1 + k + 2 * ((sgn_x + sgn_z) & 1)) & 3;  // mod 4
    assert(pow_i == 0 || pow_i == 2);
    uint8_t sgn_y = (pow_i == 2) ? 1u : 0u;
    return (ty << 1) | sgn_y;
}

LocalClifford LocalClifford::compose(const LocalClifford& next) const {
    // Returns (next ∘ *this): *this first, then next.
    auto apply = [&](uint8_t idx) -> uint8_t {
        uint8_t sgn  = idx & 1;
        uint8_t typ  = idx >> 1;
        uint8_t base = (typ == 0) ? next.x_to
                     : (typ == 2) ? next.z_to
                     : next.y_to();
        return base ^ sgn;  // flip sign bit if input was negative
    };
    return {apply(x_to), apply(z_to)};
}

// ── LocalClifford::decompose ──────────────────────────────────────────────────

std::vector<uint8_t> LocalClifford::decompose() const {
    // Static lookup table: table[x_to * 6 + z_to] = shortest gate sequence.
    // Gate indices: 0=H, 1=S, 2=Sdg.
    // Built by BFS from identity on first call.
    static bool initialized = false;
    static std::vector<uint8_t> table[36];

    if (!initialized) {
        bool visited[36] = {};
        struct Entry { uint8_t xt, zt; std::vector<uint8_t> seq; };
        std::vector<Entry> queue;
        queue.push_back({0, 4, {}});
        std::size_t head = 0;

        while (head < queue.size()) {
            auto xt  = queue[head].xt;
            auto zt  = queue[head].zt;
            auto seq = queue[head].seq;
            ++head;

            int key = xt * 6 + zt;
            if (visited[key]) continue;
            visited[key] = true;
            table[key] = seq;

            if (seq.size() >= 6) continue;  // diameter of C_1 Cayley graph ≤ 5

            LocalClifford gates[3] = {H(), S(), Sdg()};
            for (uint8_t g = 0; g < 3; ++g) {
                LocalClifford cur{xt, zt};
                auto next = cur.compose(gates[g]);
                int nkey  = next.x_to * 6 + next.z_to;
                if (!visited[nkey]) {
                    auto nseq = seq;
                    nseq.push_back(g);
                    queue.push_back({next.x_to, next.z_to, nseq});
                }
            }
        }
        initialized = true;
    }

    return table[x_to * 6 + z_to];
}

// ── GraphState metrics ────────────────────────────────────────────────────────

int GraphState::degree(int q) const {
    int d = 0;
    for (int j = 0; j < n; ++j) d += adjacency[q][j];
    return d;
}

int GraphState::max_degree() const {
    int m = 0;
    for (int q = 0; q < n; ++q) m = std::max(m, degree(q));
    return m;
}

double GraphState::avg_degree() const {
    if (n == 0) return 0.0;
    int total = 0;
    for (int q = 0; q < n; ++q) total += degree(q);
    return static_cast<double>(total) / n;
}

int GraphState::edge_count() const {
    int total = 0;
    for (int q = 0; q < n; ++q) total += degree(q);
    return total / 2;  // each edge counted twice
}

// ── LC operations ────────────────────────────────────────────────────────────

void GraphState::lc_complement(int v) {
    assert(v >= 0 && v < n);

    // Collect neighbors of v.
    std::vector<int> nbrs;
    for (int j = 0; j < n; ++j)
        if (adjacency[v][j]) nbrs.push_back(j);

    // Toggle all edges among neighbors.
    for (int a = 0; a < static_cast<int>(nbrs.size()); ++a) {
        for (int b = a + 1; b < static_cast<int>(nbrs.size()); ++b) {
            int i = nbrs[a], j = nbrs[b];
            adjacency[i][j] ^= 1;
            adjacency[j][i] ^= 1;
        }
    }

    // Update local Cliffords (Van den Nest, PRA 69, 022316):
    // τ_v = √(iX_v) · ∏_{b∈N(v)} √(−iZ_b).
    // To preserve |ψ⟩ = (⊗ L_q)|G⟩, absorb τ_v† into local Cliffords:
    //   L'_v = L_v · √(−iX)    =>  compose with {0, 3} (X→+X, Z→−Y)
    //   L'_b = L_b · √(iZ) = S =>  compose with {2, 4} (X→+Y, Z→+Z)
    LocalClifford sqrt_neg_iX = {0, 3};
    LocalClifford sqrt_iZ     = {2, 4};  // S gate
    local_cliffords[v] = local_cliffords[v].compose(sqrt_neg_iX);
    for (int b : nbrs)
        local_cliffords[b] = local_cliffords[b].compose(sqrt_iZ);
}

int GraphState::total_magic_degree(int q_count) const {
    int total = 0;
    for (int q = q_count; q < n; ++q) total += degree(q);
    return total;
}

int GraphState::max_magic_degree(int q_count) const {
    int mx = 0;
    for (int q = q_count; q < n; ++q) mx = std::max(mx, degree(q));
    return mx;
}

double GraphState::avg_magic_degree(int q_count) const {
    int t = n - q_count;
    if (t <= 0) return 0.0;
    return static_cast<double>(total_magic_degree(q_count)) / t;
}

std::vector<int> GraphState::lc_greedy_search(int q_count, int max_iter) {
    std::vector<int> sequence;
    int current_deg = total_magic_degree(q_count);

    for (int iter = 0; iter < max_iter; ++iter) {
        int best_v = -1;
        int best_deg = current_deg;

        for (int v = 0; v < n; ++v) {
            lc_complement(v);
            int new_deg = total_magic_degree(q_count);
            if (new_deg < best_deg) {
                best_deg = new_deg;
                best_v = v;
            }
            lc_complement(v);  // undo (involution)
        }

        if (best_v == -1) break;  // no improvement found
        lc_complement(best_v);
        sequence.push_back(best_v);
        current_deg = best_deg;
    }

    return sequence;
}

// ── Forward stabilizer tableau ────────────────────────────────────────────────
// Rows stored as flat vector of size 2n+1: [x_0..x_{n-1}, z_0..z_{n-1}, sign].
// sign=0 means +1, sign=1 means -1.
// We store only the n stabilizer rows (rows n..2n-1 in A-G notation).

// Forward update rules (Aaronson-Gottesman Table 1, applied per row):

static void fwd_h(std::vector<uint8_t>& row, int a, int n) {
    row[2 * n] ^= row[a] & row[n + a];
    std::swap(row[a], row[n + a]);
}

static void fwd_s(std::vector<uint8_t>& row, int a, int n) {
    row[2 * n] ^= row[a] & row[n + a];
    row[n + a] ^= row[a];
}

static void fwd_sdg(std::vector<uint8_t>& row, int a, int n) {
    // S† phase rule: r ^= x & ~z  (sign flips when x=1,z=0 only)
    row[2 * n] ^= row[a] & (row[n + a] ^ 1u);
    row[n + a] ^= row[a];
}

static void fwd_cx(std::vector<uint8_t>& row, int c, int t, int n) {
    // r ^= x_c & z_t & (x_t ^ z_c ^ 1)
    row[2 * n] ^= row[c] & row[n + t] & (row[t] ^ row[n + c] ^ 1u);
    row[t]     ^= row[c];
    row[n + c] ^= row[n + t];
}

// ── Gate-line parsing (mirrors backward_apply_gate logic) ─────────────────────

static bool starts_with_gs(const std::string& s, const char* p) {
    std::size_t len = std::strlen(p);
    return s.size() >= len && s.compare(0, len, p) == 0;
}

// Parse "q_stab[i]" or "q_magic[j]" starting at pos; returns global qubit index.
static int parse_qubit_gs(const std::string& line, std::size_t pos, int q_count) {
    auto lb  = line.find('[', pos);
    auto rb  = line.find(']', lb);
    int  idx = std::stoi(line.substr(lb + 1, rb - lb - 1));
    std::string reg = line.substr(pos, lb - pos);
    return (reg == "q_magic") ? q_count + idx : idx;
}

// Apply one MSI circuit line to all stabilizer rows (forward rules).
static void apply_forward_gate(std::vector<std::vector<uint8_t>>& stab_rows,
                               const std::string& line, int n, int q_count) {
    if (starts_with_gs(line, "h ")) {
        auto pos = line.find("q_stab[");
        if (pos == std::string::npos) {
            // h q_magic[j] — rare but handle it
            pos = line.find("q_magic[");
            if (pos == std::string::npos) return;
        }
        int a = parse_qubit_gs(line, pos, q_count);
        for (auto& row : stab_rows) fwd_h(row, a, n);

    } else if (starts_with_gs(line, "sdg ")) {
        auto pos = line.find("q_stab[");
        if (pos == std::string::npos) return;
        int a = parse_qubit_gs(line, pos, q_count);
        for (auto& row : stab_rows) fwd_sdg(row, a, n);

    } else if (starts_with_gs(line, "s ")) {
        auto pos = line.find("q_stab[");
        if (pos == std::string::npos) return;
        int a = parse_qubit_gs(line, pos, q_count);
        for (auto& row : stab_rows) fwd_s(row, a, n);

    } else if (starts_with_gs(line, "cx ")) {
        // "cx q_stab[c],<reg>[t];"
        auto p1 = line.find("q_stab[");
        if (p1 == std::string::npos) return;
        auto e1 = line.find(']', p1);
        int  c  = std::stoi(line.substr(p1 + 7, e1 - p1 - 7));
        auto comma = line.find(',', e1);
        int  t  = parse_qubit_gs(line, comma + 1, q_count);
        for (auto& row : stab_rows) fwd_cx(row, c, t, n);
    }
    // measure, if, barrier, blank: silently ignored.
}

// ── Van den Nest decomposition ────────────────────────────────────────────────

GraphState extract_graph_state(const std::vector<std::string>& circuit_list,
                               int q_count, int t_count) {
    const int n  = q_count + t_count;
    const int nc = 2 * n + 1;

    // ── Step 1: Build forward stabilizer tableau from |0⟩^n ──────────────────
    // n rows, each of size nc = [x_0..x_{n-1}, z_0..z_{n-1}, sign].
    // Initial state: Z_q stabilizer for each qubit q.
    std::vector<std::vector<uint8_t>> stab(n, std::vector<uint8_t>(nc, 0));
    for (int q = 0; q < n; ++q)
        stab[q][n + q] = 1;  // Z_q

    for (const auto& line : circuit_list)
        apply_forward_gate(stab, line, n, q_count);

    // ── Step 2: Van den Nest — Gaussian elimination on x-part ────────────────
    // stab[i][j]   = x_j component of stabilizer i  (j = 0..n-1)
    // stab[i][n+j] = z_j component of stabilizer i  (j = 0..n-1)
    // stab[i][2n]  = sign

    std::vector<LocalClifford> lc(n, LocalClifford::identity());

    for (int j = 0; j < n; ++j) {
        // Find a pivot row i >= j with x[j] == 1.
        int pivot = -1;
        for (int i = j; i < n; ++i) {
            if (stab[i][j]) { pivot = i; break; }
        }

        if (pivot == -1) {
            // No pivot in x-column j: apply local H to qubit j
            // (swap x-column j and z-column j across all rows + update signs).
            for (int i = 0; i < n; ++i) {
                // H phase update on each stabilizer row (viewing qubit j):
                stab[i][2 * n] ^= stab[i][j] & stab[i][n + j];
                std::swap(stab[i][j], stab[i][n + j]);
            }
            lc[j] = lc[j].compose(LocalClifford::H());

            // Re-scan for pivot.
            for (int i = j; i < n; ++i) {
                if (stab[i][j]) { pivot = i; break; }
            }
            // A valid stabilizer state always has a pivot after at most one H.
            assert(pivot != -1 && "Van den Nest: x-column not full rank");
        }

        // Row swap: pivot → j.
        if (pivot != j) std::swap(stab[pivot], stab[j]);

        // Clear all other rows in column j.
        for (int i = 0; i < n; ++i) {
            if (i == j || !stab[i][j]) continue;
            // Row i ^= Row j (stabilizer multiplication, mod 2 on x/z, phase via
            // Pauli product rule).
            // Phase for multiplying two Pauli rows:
            // Using the same gsum formula as pauli_mult_into (from pauli_operator.cpp).
            int gsum = 0;
            for (int k = 0; k < n; ++k) {
                int x1 = stab[j][k],     z1 = stab[j][k + n];
                int x2 = stab[i][k],     z2 = stab[i][k + n];
                if (x1 == 1 && z1 == 1)      gsum += z2 - x2;
                else if (x1 == 1 && z1 == 0) gsum += z2 * (2 * x2 - 1);
                else if (x1 == 0 && z1 == 1) gsum += x2 * (1 - 2 * z2);
            }
            int phase_exp = ((gsum + 2 * stab[j][2 * n] + 2 * stab[i][2 * n]) % 4 + 4) % 4;
            // XOR x and z parts.
            for (int k = 0; k < 2 * n; ++k)
                stab[i][k] ^= stab[j][k];
            stab[i][2 * n] = (phase_exp == 2) ? 1 : 0;
        }
    }

    // After elimination: stab[j][j] == 1 (x_j), stab[j][other_x] == 0.
    // stab[j][n+k] = adjacency[j][k].

    // ── Step 3: Fix diagonal of z-part with local S† ──────────────────────────
    // After x-elimination, row j has x_j=1 only.  If z_j=1 in the same row
    // (Y_j component), apply S† to qubit j to turn Y→X (z_j→0).
    // S† update on stabilizer row j (where x_j=1): phase ^= x_j & ~z_j = 0
    // (since z_j=1 here), then z_j ^= x_j → 0.
    // Other rows k≠j: x_j=0 (A=I), so no change.
    for (int j = 0; j < n; ++j) {
        if (stab[j][n + j]) {
            // z_j = 1 while x_j = 1 → Y_j present; apply S†.
            stab[j][2 * n] ^= stab[j][j] & (stab[j][n + j] ^ 1u);  // phase: x & ~z = 1 & 0 = 0
            stab[j][n + j] ^= stab[j][j];  // z_j = 0
            lc[j] = lc[j].compose(LocalClifford::Sdg());
        }
    }

    // ── Step 4: Build GraphState ──────────────────────────────────────────────
    GraphState gs;
    gs.n = n;
    gs.adjacency.assign(n, std::vector<int>(n, 0));
    gs.local_cliffords = lc;

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            gs.adjacency[i][j] = stab[i][n + j];

    // Sanity: adjacency must be symmetric and have zero diagonal.
    // (Not enforced by assert in release, but checked in tests.)
    return gs;
}
