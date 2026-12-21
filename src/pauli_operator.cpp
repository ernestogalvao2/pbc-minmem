// pauli_operator.cpp — implementation of the Pauli operator engine.
// Originally a faithful port of the Python Pauli_Operator class from c_and_c.py.
// [OPT FORK] Forked from ../PBC_cpp/ for algorithmic experimentation.

#include "pauli_operator.h"

#include <algorithm>
#include <cassert>
#include <sstream>
#include <stdexcept>

// ===== PauliOperator =====

PauliOperator::PauliOperator(std::vector<uint8_t> bv)
    : bin_vec(std::move(bv)) {}

int PauliOperator::magic_weight(int q_count) const {
    int nn = n();
    int weight = 0;
    for (int i = q_count; i < nn; ++i) {
        if (bin_vec[i] == 1 || bin_vec[i + nn] == 1)
            ++weight;
    }
    return weight;
}

void PauliOperator::h(int i) {
    int nn = n();
    bin_vec.back() = (bin_vec.back() + bin_vec[i] * bin_vec[i + nn]) % 2;
    if (bin_vec[i] != bin_vec[i + nn])
        std::swap(bin_vec[i], bin_vec[i + nn]);
}

void PauliOperator::s(int i) {
    int nn = n();
    bin_vec.back() = (bin_vec.back() + bin_vec[i] * bin_vec[i + nn]) % 2;
    if (bin_vec[i] == 1)
        bin_vec[i + nn] = (bin_vec[i + nn] + 1) % 2;
}

void PauliOperator::sdg(int i) {
    int nn = n();
    bin_vec.back() =
        (bin_vec.back() + bin_vec[i] * (bin_vec[i + nn] + 1)) % 2;
    if (bin_vec[i] == 1)
        bin_vec[i + nn] = (bin_vec[i + nn] + 1) % 2;
}

void PauliOperator::cx(int i, int j) {
    int nn = n();
    bin_vec.back() =
        (bin_vec.back() +
         bin_vec[i] * bin_vec[j + nn] *
             (bin_vec[j] + bin_vec[i + nn] + 1)) %
        2;
    if (bin_vec[i] == 1)
        bin_vec[j] = (bin_vec[j] + 1) % 2;
    if (bin_vec[j + nn] == 1)
        bin_vec[i + nn] = (bin_vec[i + nn] + 1) % 2;
}

void PauliOperator::v(const PauliOperator& P, const PauliOperator& Q,
                       int sP, int sQ) {
    int symprodP = symplectic_inner_product(P);
    int symprodQ = symplectic_inner_product(Q);

    if (symprodP == 0 && symprodQ == 1) {
        PauliOperator RPQ = RPQproduct(P, Q);
        bin_vec = RPQ.bin_vec;
        bin_vec.back() = (bin_vec.back() + sP + sQ) % 2;

    } else if (symprodP == 1 && symprodQ == 0) {
        PauliOperator RPQ = RPQproduct(P, Q);
        bin_vec = RPQ.bin_vec;
        bin_vec.back() = (bin_vec.back() + sP + sQ + 1) % 2;

    } else if (symprodP == 1 && symprodQ == 1) {
        bin_vec.back() = (bin_vec.back() + 1) % 2;
    }
    // symprodP == 0 && symprodQ == 0 → no change
}

void PauliOperator::gen_update(const std::vector<std::string>& gate_sequence,
                                int q_count) {
    for (const auto& line : gate_sequence) {
        if (line.rfind("h ", 0) == 0) {
            // parse "h q_stab[<i>];"
            auto pos = line.find("q_stab[");
            auto end = line.find(']', pos);
            int i = std::stoi(line.substr(pos + 7, end - pos - 7));
            this->h(i);

        } else if (line.rfind("s ", 0) == 0) {
            auto pos = line.find("q_stab[");
            auto end = line.find(']', pos);
            int i = std::stoi(line.substr(pos + 7, end - pos - 7));
            this->sdg(i);  // propagating right-to-left ⇒ S†

        } else if (line.rfind("cx ", 0) == 0) {
            // parse "cx q_stab[<i>],q_stab[<j>];" or "cx q_stab[<i>],q_magic[<j>];"
            auto p1 = line.find("q_stab[");
            auto e1 = line.find(']', p1);
            int i = std::stoi(line.substr(p1 + 7, e1 - p1 - 7));

            auto comma = line.find(',', e1);
            auto bracket = line.find('[', comma);
            auto e2 = line.find(']', bracket);
            int j_raw = std::stoi(line.substr(bracket + 1, e2 - bracket - 1));

            // detect register name between comma and bracket
            auto reg_start = comma + 1;
            std::string reg = line.substr(reg_start, bracket - reg_start);
            int j;
            if (reg == "q_stab")
                j = j_raw;
            else if (reg == "q_magic")
                j = j_raw + q_count;
            else
                j = j_raw;
            this->cx(i, j);

        } else if (line.rfind("v ", 0) == 0) {
            // parse "v <sP> <sQ> <binP> <binQ>;"
            std::istringstream iss(line);
            std::string token;
            iss >> token; // "v"
            int sP, sQ;
            iss >> sP >> sQ;
            std::string strP, strQ;
            iss >> strP >> strQ;
            // strip trailing ';' if present
            if (!strQ.empty() && strQ.back() == ';')
                strQ.pop_back();

            std::vector<uint8_t> bvP, bvQ;
            for (char c : strP) bvP.push_back(c - '0');
            for (char c : strQ) bvQ.push_back(c - '0');
            PauliOperator P(bvP), Q(bvQ);
            this->v(P, Q, sP, sQ);
        }
    }
}

std::string PauliOperator::to_string() const {
    std::string result;
    int nn = n();
    result += (bin_vec.back() == 0) ? '+' : '-';
    for (int i = 0; i < nn; ++i) {
        uint8_t x = bin_vec[i];
        uint8_t z = bin_vec[i + nn];
        if (x == 0 && z == 0) result += 'I';
        else if (x == 0 && z == 1) result += 'Z';
        else if (x == 1 && z == 0) result += 'X';
        else result += 'Y';
    }
    return result;
}

int PauliOperator::symplectic_inner_product(const PauliOperator& P) const {
    const int nn = n();
    const uint8_t* ax = bin_vec.data();
    const uint8_t* az = ax + nn;
    const uint8_t* bx = P.bin_vec.data();
    const uint8_t* bz = bx + nn;
    unsigned acc = 0;
    for (int i = 0; i < nn; ++i)
        acc ^= (ax[i] & bz[i]) ^ (az[i] & bx[i]);
    return static_cast<int>(acc & 1u);
}

PauliOperator PauliOperator::RPQproduct(const PauliOperator& P,
                                         const PauliOperator& Q) const {
    int nc = nr_columns();
    int nn = n();

    std::vector<uint8_t> PQ_prod(nc, 0);
    std::vector<uint8_t> RPQ_prod(nc, 0);

    // Step 1: multiply P and Q (bitwise mod 2 for the Pauli part)
    for (int i = 0; i < nc - 1; ++i)
        PQ_prod[i] = (P.bin_vec[i] + Q.bin_vec[i]) % 2;

    // Phase contribution for P*Q (powers of i, mod 4)
    int contribution = 0;
    for (int i = 0; i < nn; ++i) {
        uint8_t px = P.bin_vec[i], pz = P.bin_vec[nn + i];
        uint8_t qx = Q.bin_vec[i], qz = Q.bin_vec[nn + i];

        if (px == 1 && pz == 0) {
            if (qx == 1 && qz == 1) contribution += 1;
            else if (qx == 0 && qz == 1) contribution += 3;
        } else if (px == 1 && pz == 1) {
            if (qx == 1 && qz == 0) contribution += 3;
            else if (qx == 0 && qz == 1) contribution += 1;
        } else if (px == 0 && pz == 1) {
            if (qx == 1 && qz == 0) contribution += 1;
            else if (qx == 1 && qz == 1) contribution += 3;
        }
    }
    int pq_phase = (2 * P.bin_vec.back() + 2 * Q.bin_vec.back() +
                    contribution) %
                   4;

    // Step 2: multiply R (= this) with PQ
    for (int i = 0; i < nc - 1; ++i)
        RPQ_prod[i] = (bin_vec[i] + PQ_prod[i]) % 2;

    contribution = 0;
    for (int i = 0; i < nn; ++i) {
        uint8_t rx = bin_vec[i], rz = bin_vec[nn + i];
        uint8_t pqx = PQ_prod[i], pqz = PQ_prod[nn + i];

        if (rx == 1 && rz == 0) {
            if (pqx == 1 && pqz == 1) contribution += 1;
            else if (pqx == 0 && pqz == 1) contribution += 3;
        } else if (rx == 1 && rz == 1) {
            if (pqx == 1 && pqz == 0) contribution += 3;
            else if (pqx == 0 && pqz == 1) contribution += 1;
        } else if (rx == 0 && rz == 1) {
            if (pqx == 1 && pqz == 0) contribution += 1;
            else if (pqx == 1 && pqz == 1) contribution += 3;
        }
    }
    int rpq_phase = (2 * bin_vec.back() + pq_phase + contribution) % 4;
    if (rpq_phase == 2) rpq_phase = 1;

    RPQ_prod.back() = static_cast<uint8_t>(rpq_phase);
    return PauliOperator(RPQ_prod);
}

PauliOperator::IndependenceResult PauliOperator::is_independent(
    int q_count, int t_count,
    const std::vector<PauliOperator>& pipc_Paulis,
    BitMatrix& M) const {

    // Check if the Pauli is trivial on the magic (ancilla) qubits
    bool trivial = true;
    for (int i = q_count; i < q_count + t_count; ++i) {
        if (bin_vec[i] != 0) { trivial = false; break; }
    }
    if (trivial) {
        int nn = n();
        for (int i = 2 * q_count + t_count; i < 2 * nn; ++i) {
            if (bin_vec[i] != 0) { trivial = false; break; }
        }
    }
    if (trivial) {
        return {IndependenceResult::DETERMINISTIC,
                static_cast<int>(bin_vec.back()), {}};
    }

    int pipc_size = static_cast<int>(pipc_Paulis.size());

    // Column layout: [x_magic(t_count) | z_magic(t_count) | sign(1) | tracking(t_count+1)]
    // Total = 3*t_count + 2
    int total_cols = 3 * t_count + 2;
    int sel_cols = 2 * t_count;

    // Helper: fill the symplectic + sign portion of a row
    auto fill_row = [&](int r) {
        // x-part of magic qubits: bin_vec[q_count .. q_count+t_count)
        M.set_range(r, 0, &bin_vec[q_count], t_count);
        // z-part of magic qubits + sign: bin_vec[2*q_count+t_count .. 2*q_count+2*t_count+1)
        M.set_range(r, t_count, &bin_vec[2 * q_count + t_count], t_count + 1);
    };

    if (pipc_size == q_count) {
        // First independent Pauli — initialize BitMatrix
        if (M.total_cols_ == 0)
            M = BitMatrix(total_cols);
        int r = M.push_row();
        fill_row(r);
        // Tracking: position 0 → column sel_cols + 1
        M.set(r, sel_cols + 1, 1);
        return {IndependenceResult::INDEPENDENT, 0, {}};
    }

    // General case
    int position = M.num_rows();
    int r = M.push_row();
    fill_row(r);
    // Tracking: set bit at (sel_cols + 1 + position)
    M.set(r, sel_cols + 1 + position, 1);

    auto kernel = nullspace(M);

    if (kernel.empty()) {
        return {IndependenceResult::INDEPENDENT, 0, {}};
    } else {
        return {IndependenceResult::DEPENDENT, 0, kernel};
    }
}

int PauliOperator::is_commuting(
    int q_count, int t_count,
    const std::vector<PauliOperator>& pipc_Paulis,
    const std::vector<PauliOperator>* reduced_pipc_cache) const {

    // Check anti-commutation with the initial Z operators (indices 0..q_count-1)
    for (int index = 0; index < q_count; ++index) {
        if (bin_vec[index] == 1)
            return index;
    }

    // Reduce self to magic-qubit sub-vector (once, reused for all comparisons).
    PauliOperator P_reduced = reduce_pauli(*this, q_count, t_count);

    // Use cached reductions if available; otherwise compute on the fly.
    if (reduced_pipc_cache) {
        int index = q_count;
        for (const auto& red : *reduced_pipc_cache) {
            if (P_reduced.symplectic_inner_product(red) == 1)
                return index;
            ++index;
        }
    } else {
        int nn = n();
        int index = q_count;
        for (int k = q_count; k < static_cast<int>(pipc_Paulis.size()); ++k) {
            const auto& Qvec = pipc_Paulis[k].bin_vec;
            std::vector<uint8_t> red;
            red.reserve(2 * t_count + 1);
            for (int i = q_count; i < q_count + t_count; ++i)
                red.push_back(Qvec[i]);
            for (int i = 2 * q_count + t_count; i < 2 * nn + 1; ++i)
                red.push_back(Qvec[i]);
            PauliOperator Q_reduced(std::move(red));
            if (P_reduced.symplectic_inner_product(Q_reduced) == 1)
                return index;
            ++index;
        }
    }

    return -1;  // commutes with all
}

// ===== Free functions =====

PauliOperator reduce_pauli(const PauliOperator& P, int q_count, int t_count) {
    int nn = P.n();
    std::vector<uint8_t> red;
    red.reserve(2 * t_count + 1);
    for (int i = q_count; i < q_count + t_count; ++i)
        red.push_back(P.bin_vec[i]);
    for (int i = 2 * q_count + t_count; i < 2 * nn + 1; ++i)
        red.push_back(P.bin_vec[i]);
    return PauliOperator(std::move(red));
}

std::vector<uint8_t> pauli_mult(int q_count, const PauliOperator& P1,
                                const PauliOperator& P2) {
    int nc = P1.nr_columns();
    int nn = (nc - 1) / 2;
    const auto& v1 = P1.bin_vec;
    const auto& v2 = P2.bin_vec;

    std::vector<uint8_t> res(nc, 0);
    for (int j = 0; j < nc - 1; ++j)
        res[j] = (v1[j] + v2[j]) % 2;

    int gsum = 0;
    for (int j = q_count; j < nn; ++j) {
        int x1 = v1[j], z1 = v1[j + nn];
        int x2 = v2[j], z2 = v2[j + nn];

        if (x1 == 1 && z1 == 1)
            gsum += z2 - x2;
        else if (x1 == 1 && z1 == 0)
            gsum += z2 * (2 * x2 - 1);
        else if (x1 == 0 && z1 == 1)
            gsum += x2 * (1 - 2 * z2);
    }
    gsum = ((gsum + 2 * v1.back() + 2 * v2.back()) % 4 + 4) % 4;

    if (gsum == 0) res.back() = 0;
    else if (gsum == 2) res.back() = 1;
    // gsum == 1 or 3 shouldn't occur for Hermitian Paulis

    return res;
}

void pauli_mult_into(int q_count, const uint8_t* v1, const uint8_t* v2,
                     uint8_t* dst, int nc) {
    const int nn = (nc - 1) / 2;
    for (int j = 0; j < nc - 1; ++j)
        dst[j] = v1[j] ^ v2[j];

    // Branchless LUT indexed by (x1<<3 | z1<<2 | x2<<1 | z2) -> phase in {-1, 0, +1}.
    static constexpr int8_t G_LUT[16] = {
         0,  0,  0,  0,   // I * {I, Z, X, Y}
         0,  0,  1, -1,   // Z * {I, Z, X, Y}
         0, -1,  0,  1,   // X * {I, Z, X, Y}
         0,  1, -1,  0    // Y * {I, Z, X, Y}
    };
    int gsum = 0;
    const uint8_t* z1 = v1 + nn;
    const uint8_t* z2 = v2 + nn;
    for (int j = q_count; j < nn; ++j) {
        gsum += G_LUT[(v1[j] << 3) | (z1[j] << 2) | (v2[j] << 1) | z2[j]];
    }
    gsum = ((gsum + 2 * v1[nc - 1] + 2 * v2[nc - 1]) % 4 + 4) % 4;
    dst[nc - 1] = (gsum == 2) ? 1 : 0;
}

static bool nullspace_reduce_last(BitMatrix& matrix, int& sel_cols_out) {
    const int n_rows = matrix.num_rows();
    const int total_cols = matrix.num_cols();
    const int t_count = (total_cols - 2) / 3;
    const int sel_cols = 2 * t_count;
    sel_cols_out = sel_cols;
    const int last = n_rows - 1;

    // Initialize col_to_row_ cache on first use.
    if (matrix.col_to_row_.empty())
        matrix.col_to_row_.assign(sel_cols, -1);

    // Ensure any newly pushed uncached rows before `last` have cached pivots.
    if (matrix.cached_rows_ < last) {
        for (int r = matrix.cached_rows_; r < last; ++r) {
            if (matrix.pivot_col_[r] < 0) {
                const int c = matrix.first_set_bit(r, 0, sel_cols);
                if (c >= 0) {
                    matrix.pivot_col_[r] = c;
                    matrix.col_to_row_[c] = r;
                }
            }
        }
        matrix.cached_rows_ = last;
    }

    // Row-reduce the last row using cached pivots (word-by-word scan, zero-branch jump).
    const int nw = matrix.n_words_;
    uint64_t* __restrict__ last_row = matrix.row_ptr(last);
    const int* __restrict__ c2r = matrix.col_to_row_.data();
    const int full_sel = sel_cols >> 6;
    const int rem_sel = sel_cols & 63;
    const uint64_t tail_mask = rem_sel ? ((uint64_t(1) << rem_sel) - 1) : ~uint64_t(0);
    const int sel_words = (sel_cols + 63) >> 6;

    int first_free = -1;
    for (int w = 0; w < sel_words; ++w) {
        const uint64_t wmask = (w == full_sel && rem_sel) ? tail_mask : ~uint64_t(0);
        uint64_t cur = last_row[w] & wmask;
        while (cur) {
            const int bit = __builtin_ctzll(cur);
            const int c = (w << 6) + bit;
            const int r = c2r[c];
            if (r >= 0) {
                const uint64_t* __restrict__ pr = matrix.row_ptr(r);
                for (int k = w; k < nw; ++k) last_row[k] ^= pr[k];
                cur = last_row[w] & wmask;
                // Mask off already-passed free bits in word w (bits < bit).
                if (bit > 0) cur &= ~((uint64_t(1) << bit) - 1);
            } else {
                if (first_free < 0) first_free = c;
                cur &= cur - 1;
            }
        }
    }

    if (first_free < 0) {
        return true;  // Dependent: all bits in [0, sel_cols) are zero
    }
    // Independent: first_free is guaranteed to be the smallest set bit in [0, sel_cols).
    matrix.pivot_col_[last] = first_free;
    matrix.col_to_row_[first_free] = last;
    matrix.cached_rows_ = n_rows;
    return false;
}

std::vector<int> nullspace(BitMatrix& matrix) {
    const int n_rows = matrix.num_rows();
    int sel_cols = 0;
    if (nullspace_reduce_last(matrix, sel_cols)) {
        std::vector<int> kernel = matrix.extract(n_rows - 1, sel_cols + 1, n_rows);
        matrix.pop_back();
        return kernel;
    }
    return {};
}

bool nullspace_into(BitMatrix& matrix, std::vector<int>& out_indices) {
    const int n_rows = matrix.num_rows();
    int sel_cols = 0;
    if (nullspace_reduce_last(matrix, sel_cols)) {
        matrix.extract_set_bits(n_rows - 1, sel_cols + 1, n_rows - 1, out_indices);
        matrix.pop_back();
        return true;
    }
    return false;
}

std::pair<std::vector<PauliOperator>, std::vector<int>> initialize_lists(
    int q_count, int t_count) {
    std::vector<PauliOperator> pauli_list;
    std::vector<int> outcome_list;
    int total = q_count + t_count;

    for (int row = 0; row < q_count; ++row) {
        std::vector<uint8_t> bv(2 * total + 1, 0);
        bv[row + total] = 1;  // Z on qubit `row`
        pauli_list.emplace_back(std::move(bv));
        outcome_list.push_back(0);
    }
    return {pauli_list, outcome_list};
}
