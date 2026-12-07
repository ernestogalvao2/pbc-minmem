// nf_tree.cpp — [2b, 2026-12-03] PBC normal-form tree and free-gadget removal.
// See nf_tree.h.

#include "nf_tree.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {

bool starts_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

bool has_aux(const MsiResult& msi) {
    if (msi.n_aux > 0) return true;
    for (const auto& l : msi.circuit_list)
        if (l.rfind("creg c_aux[", 0) == 0) return true;
    return false;
}

bool all_t_like(const MsiResult& msi) {
    if (msi.n_rot > 0 || has_aux(msi)) return false;
    for (const auto& b : msi.magic_blocks)
        if (!is_t_like(b.kind)) return false;
    return true;
}

// [2b S3] Every block is T, T†, CS, CS† or CCZ, there are no rotations and no reduced blocks.
bool diagonal_level3_only(const MsiResult& msi) {
    if (msi.n_rot > 0 || has_aux(msi)) return false;
    for (const auto& b : msi.magic_blocks)
        if (b.kind == GadgetKind::Rot) return false;
    return true;
}

// Block index of each magic qubit (-1 if none).
std::vector<int> block_of_qubit(const MsiResult& msi) {
    std::vector<int> out(msi.t_count, -1);
    for (size_t i = 0; i < msi.magic_blocks.size(); ++i) {
        const auto& b = msi.magic_blocks[i];
        for (int j = 0; j < b.size; ++j)
            if (b.first + j < msi.t_count) out[b.first + j] = static_cast<int>(i);
    }
    return out;
}

// Index inside "reg[...]" starting at position pos (pos points at the '[').
int bracket_int(const std::string& s, size_t lb) {
    size_t rb = s.find(']', lb);
    return std::stoi(s.substr(lb + 1, rb - lb - 1));
}

// For each measure line in circuit order: the magic qubit it measures, or -1 (readout).
std::vector<int> measured_magic(const std::vector<std::string>& lines) {
    std::vector<int> out;
    for (const auto& l : lines) {
        if (!starts_with(l, "measure ")) continue;
        if (starts_with(l, "measure q_magic["))
            out.push_back(bracket_int(l, l.find('[')));
        else
            out.push_back(-1);
    }
    return out;
}

void sym_diff(std::set<int>& a, int x) {
    if (!a.erase(x)) a.insert(x);
}
void sym_diff(std::set<int>& a, const std::set<int>& b) {
    for (int x : b) sym_diff(a, x);
}

// ---- GF(2) column-span test on bitsets of R rows ----
using Bits = std::vector<uint64_t>;

Bits zero_bits(int R) { return Bits((R + 63) / 64, 0); }
void set_bit(Bits& b, int r) { b[r / 64] |= uint64_t(1) << (r % 64); }
int low_bit(const Bits& b) {
    for (size_t w = 0; w < b.size(); ++w)
        if (b[w]) return static_cast<int>(w * 64 + __builtin_ctzll(b[w]));
    return -1;
}
void xor_into(Bits& a, const Bits& b) {
    for (size_t w = 0; w < a.size(); ++w) a[w] ^= b[w];
}
void and_into(Bits& a, const Bits& mask) {
    for (size_t w = 0; w < a.size(); ++w) a[w] &= mask[w];
}

struct Gf2Basis {
    std::vector<std::pair<int, Bits>> rows;   // (pivot bit, vector), pivots distinct
    Bits reduce(Bits v) const {
        for (const auto& [p, b] : rows)
            if ((v[p / 64] >> (p % 64)) & 1) xor_into(v, b);
        return v;
    }
    void add(Bits v) {
        v = reduce(v);
        int p = low_bit(v);
        if (p < 0) return;
        for (auto& [q, b] : rows)                     // keep the basis fully reduced
            if ((b[p / 64] >> (p % 64)) & 1) xor_into(b, v);
        rows.emplace_back(p, std::move(v));
    }
};

std::string py_list(const std::vector<int>& v) {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < v.size(); ++i) o << (i ? ", " : "") << v[i];
    o << "]";
    return o.str();
}

}  // namespace

// ---------------------------------------------------------------------------

std::string NfTree::magic_string(int i) const {
    const auto& b = quantum[i].bin_vec;
    const int n = q_count + t_count;
    std::string s(1, b.back() ? '-' : '+');
    for (int j = 0; j < t_count; ++j) {
        int x = b[q_count + j], z = b[n + q_count + j];
        s += x ? (z ? 'Y' : 'X') : (z ? 'Z' : 'I');
    }
    return s;
}

std::vector<PauliOperator> reference_raw_paulis(const MsiResult& msi) {
    // Same back-propagation as find_new_Pauli (pbc_compiler.cpp), kept local so that
    // qasm_parser.o does not depend on pbc_compiler.o.  Gate lines h/s/cx before each
    // measure line, in reverse order; if-lines (corrections) are skipped = reference branch.
    const int q = msi.q_count, t = msi.t_count, n = q + t;
    std::vector<PauliOperator> rows;
    std::vector<std::string> gates;                 // unconditional gates seen so far
    for (const auto& line : msi.circuit_list) {
        if (starts_with(line, "h ") || starts_with(line, "s ") || starts_with(line, "cx ")) {
            gates.push_back(line);
        } else if (starts_with(line, "measure ")) {
            std::vector<uint8_t> bv(2 * n + 1, 0);
            const size_t lb = line.find('[');
            const int i = bracket_int(line, lb);
            if (starts_with(line, "measure q_stab[")) bv[n + i] = 1;
            else if (starts_with(line, "measure q_magic[")) bv[n + q + i] = 1;
            PauliOperator P(bv);
            std::vector<std::string> rev(gates.rbegin(), gates.rend());
            P.gen_update(rev, q);
            rows.push_back(std::move(P));
        }
    }
    return rows;
}

NfTree build_nf_tree(const MsiResult& msi) {
    if (has_aux(msi))
        throw std::runtime_error("--nf-tree: not available after CS/CCZ blocks were reduced "
                                 "(their Z measurements condition Cliffords on data qubits)");
    if (!all_t_like(msi)) throw TOnlyPathError("--nf-tree");
    const int q = msi.q_count, t = msi.t_count;

    NfTree tr;
    tr.q_count = q;
    tr.t_count = t;
    // Rows in the paper's order: gadget measurements (circuit order), then readouts.  The
    // parser hoists each readout to just after the last gate on its qubit, so in the MSI a
    // readout can precede later gadgets.  Reference raw Paulis carry no corrections, so
    // they do not depend on the processing order; the classification uses this one.
    const std::vector<PauliOperator> raw0 = reference_raw_paulis(msi);
    const std::vector<int> mm0 = measured_magic(msi.circuit_list);
    const int L = static_cast<int>(raw0.size());
    if (static_cast<int>(mm0.size()) != L)
        throw std::logic_error("build_nf_tree: measure-line count mismatch");
    std::vector<int> mm;
    for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i < L; ++i)
            if ((mm0[i] >= 0) == (pass == 0)) { tr.raw.push_back(raw0[i]); mm.push_back(mm0[i]); }
    for (int i = 0; i < L; ++i)
        if (mm[i] >= 0) ++tr.n_gadget_meas;
    std::set<int> tdg(msi.tdg_indices.begin(), msi.tdg_indices.end());

    // ---- port of PACTS compile_branch() ----
    std::vector<PauliOperator> branch = tr.raw;              // updated in place by v()
    auto lists = initialize_lists(q, t);
    std::vector<PauliOperator> pipc = std::move(lists.first);   // Z_0..Z_{q-1}, then quantum
    BitMatrix M;
    std::vector<std::set<int>> signs(L);
    tr.correlats.assign(L, {});
    tr.pseudo.assign(L, 0);

    auto qtype_index = [&](int nth) {        // measurement index of the nth 'q' so far
        int c = 0;
        for (int j = 0; j < static_cast<int>(tr.types.size()); ++j)
            if (tr.types[j] == "q" && c++ == nth) return j;
        throw std::logic_error("build_nf_tree: quantum index out of range");
    };

    for (int count = 0; count < L; ++count) {
        PauliOperator& cur = branch[count];
        const int ac = cur.is_commuting(q, t, pipc);
        if (ac != -1) {
            tr.types.push_back("a");
            const PauliOperator P = pipc[ac];
            const PauliOperator Q = cur;
            for (int i = count + 1; i < L; ++i) {
                std::vector<uint8_t> before(branch[i].bin_vec.begin(), branch[i].bin_vec.end() - 1);
                branch[i].v(P, Q, 0, 0);
                std::vector<uint8_t> after(branch[i].bin_vec.begin(), branch[i].bin_vec.end() - 1);
                if (count >= tr.n_gadget_meas && before != after) {
                    if (ac < q) {
                        sym_diff(signs[i], count);
                        sym_diff(signs[i], signs[count]);
                    } else {
                        const int gen = qtype_index(ac - q);
                        sym_diff(signs[i], gen);
                        sym_diff(signs[i], signs[gen]);
                        sym_diff(signs[i], count);
                        sym_diff(signs[i], signs[count]);
                    }
                }
            }
        } else {
            auto ind = cur.is_independent(q, t, pipc, M);
            if (count < tr.n_gadget_meas) {
                tr.types.push_back("q");
                pipc.push_back(cur);
                tr.branchers.push_back(count);
            } else if (ind.tag == PauliOperator::IndependenceResult::DETERMINISTIC) {
                tr.types.push_back("d1");
                tr.pseudo[count] = ind.outcome;
            } else if (ind.tag == PauliOperator::IndependenceResult::DEPENDENT) {
                tr.types.push_back("d2");
                const int nr = static_cast<int>(ind.kernel.size());
                PauliOperator prod(std::vector<uint8_t>(cur.bin_vec.size(), 0));
                for (int i = 0; i < nr - 1; ++i) {
                    if (!ind.kernel[i]) continue;
                    const int gen = qtype_index(i);
                    tr.correlats[count].push_back(std::to_string(gen));
                    prod = PauliOperator(pauli_mult(q, prod, pipc[q + i]));
                    sym_diff(signs[count], signs[gen]);
                }
                tr.correlats[count].push_back(prod.bin_vec.back() == cur.bin_vec.back() ? "+" : "-");
            } else {
                tr.types.push_back("q");
                pipc.push_back(cur);
            }
        }
    }

    tr.signs.resize(L);
    for (int i = 0; i < L; ++i) tr.signs[i].assign(signs[i].begin(), signs[i].end());
    for (int i = 0; i < L; ++i) {
        if (tr.types[i] == "q") { tr.pipc.push_back(i); ++tr.r; }
        else if (tr.types[i] == "a") ++tr.A;
        else ++tr.D;
    }
    tr.quantum.assign(pipc.begin() + q, pipc.end());
    for (int b : tr.branchers) {
        tr.corr_qubit.push_back(mm[b]);
        tr.corr_is_sdg.push_back(tdg.count(mm[b]) ? 0 : 1);   // T: S^m on data = S†^m on magic
    }

    // ---- adaptive layers (contiguous) and dependency-DAG depth ----
    std::map<int, int> qubit_of;            // brancher measurement -> magic qubit
    for (size_t i = 0; i < tr.branchers.size(); ++i) qubit_of[tr.branchers[i]] = tr.corr_qubit[i];
    auto sees = [&](const PauliOperator& P, int j) { return P.bin_vec[q + j] != 0; };   // X or Y
    std::set<int> cur_layer;
    for (size_t i = 0; i < tr.quantum.size(); ++i) {
        bool split = tr.layers == 0;
        for (int j : cur_layer) split = split || sees(tr.quantum[i], j);
        if (split) { ++tr.layers; cur_layer.clear(); }
        auto it = qubit_of.find(tr.pipc[i]);
        if (it != qubit_of.end()) cur_layer.insert(it->second);
    }
    std::vector<int> depth(tr.quantum.size(), 1);
    for (size_t j = 0; j < tr.quantum.size(); ++j) {
        for (size_t i = 0; i < j; ++i) {
            auto it = qubit_of.find(tr.pipc[i]);
            if (it != qubit_of.end() && sees(tr.quantum[j], it->second))
                depth[j] = std::max(depth[j], depth[i] + 1);
        }
        tr.depth_dag = std::max(tr.depth_dag, depth[j]);
    }
    return tr;
}

void write_nf_tree(const NfTree& tr, const std::string& path) {
    std::ofstream o(path);
    if (!o) throw std::runtime_error("cannot write " + path);
    for (size_t i = 0; i < tr.quantum.size(); ++i) o << tr.magic_string(static_cast<int>(i)) << "\n";
    o << "\nType of each of the measurements: [";
    for (size_t i = 0; i < tr.types.size(); ++i) o << (i ? ", " : "") << "'" << tr.types[i] << "'";
    o << "]\n\nBranching at gadget measurements: " << py_list(tr.branchers) << "\n";
    o << "\nReassignment of qubits for branchers (i.e., Sdg gates): {";
    for (size_t i = 0; i < tr.branchers.size(); ++i)
        o << (i ? ", " : "") << tr.branchers[i] << ": " << tr.corr_qubit[i];
    o << "}\n\nPhase gate on the magic qubit when the brancher's outcome is 1: {";
    for (size_t i = 0; i < tr.branchers.size(); ++i)
        o << (i ? ", " : "") << tr.branchers[i] << ": '" << (tr.corr_is_sdg[i] ? "sdg" : "s") << "'";
    o << "}\n\nIdentifying PIPC: " << py_list(tr.pipc) << "\n";
    o << "\nClassical tracking of sign flipping: {";
    for (size_t i = 0; i < tr.signs.size(); ++i)
        o << (i ? ", " : "") << i << ": " << py_list(tr.signs[i]);
    o << "}\n\nClassical correlations of outcomes: {";
    for (size_t i = 0; i < tr.correlats.size(); ++i) {
        o << (i ? ", " : "") << i << ": [";
        for (size_t j = 0; j < tr.correlats[i].size(); ++j) {
            const auto& c = tr.correlats[i][j];
            o << (j ? ", " : "") << (c == "+" || c == "-" ? "'" + c + "'" : c);
        }
        o << "]";
    }
    o << "}\n\nPseudo-outcomes: " << py_list(tr.pseudo) << "\n";
    o << "\nAdaptive layers (contiguous): " << tr.layers
      << "\nDependency depth (DAG): " << tr.depth_dag
      << "\nCounts: A = " << tr.A << ", D = " << tr.D << ", r = " << tr.r
      << " (magic qubits " << tr.t_count << ")\n";
}

std::vector<int> free_gadgets(const MsiResult& msi) {
    if (!diagonal_level3_only(msi) || msi.t_count == 0) return {};
    const std::vector<int> blk = block_of_qubit(msi);
    auto t_like = [&](int k) { return blk[k] >= 0 && is_t_like(msi.magic_blocks[blk[k]].kind); };
    const int q = msi.q_count, t = msi.t_count;
    const auto raw = reference_raw_paulis(msi);
    const int R = static_cast<int>(raw.size());
    const std::vector<int> mm = measured_magic(msi.circuit_list);
    std::vector<int> row_of(t, -1);                       // gadget row of each magic qubit
    for (int r = 0; r < R; ++r) if (mm[r] >= 0) row_of[mm[r]] = r;

    std::vector<Bits> N(q, zero_bits(R)), MX(t, zero_bits(R));
    for (int r = 0; r < R; ++r) {
        const auto& b = raw[r].bin_vec;
        for (int j = 0; j < q; ++j) if (b[j]) set_bit(N[j], r);
        for (int k = 0; k < t; ++k) if (b[q + k]) set_bit(MX[k], r);
    }
    Bits mask = zero_bits(R);
    for (int r = 0; r < R; ++r) set_bit(mask, r);
    std::vector<char> freed(t, 0);
    while (true) {
        Gf2Basis basis;
        for (int j = 0; j < q; ++j) { Bits c = N[j]; and_into(c, mask); basis.add(std::move(c)); }
        std::vector<int> fresh;
        for (int k = 0; k < t; ++k) {
            if (freed[k]) continue;
            Bits c = MX[k];
            and_into(c, mask);
            if (low_bit(basis.reduce(std::move(c))) < 0) fresh.push_back(k);
        }
        // [2b S3] Only T/T† gadgets are deleted, so only their rows leave the tableau (the
        // closure = iterated deletion).  A free qubit of a CS/CCZ block is reported once no T
        // is left to free; it is not masked (reduce_blocks keeps a Z measurement of its wire).
        std::vector<int> fresh_t;
        for (int k : fresh) if (t_like(k)) fresh_t.push_back(k);
        if (fresh_t.empty()) {
            for (int k : fresh) freed[k] = 1;
            break;
        }
        fresh = std::move(fresh_t);
        for (int k : fresh) {
            freed[k] = 1;
            const int r = row_of[k];
            if (r >= 0) mask[r / 64] &= ~(uint64_t(1) << (r % 64));
        }
    }
    std::vector<int> out;
    for (int k = 0; k < t; ++k) if (freed[k]) out.push_back(k);
    return out;
}

MsiResult delete_gadgets(const MsiResult& msi, const std::vector<int>& ks) {
    if (ks.empty()) return msi;
    if (!diagonal_level3_only(msi)) throw TOnlyPathError("--free-gadgets");
    const int t = msi.t_count;
    const std::vector<int> blk = block_of_qubit(msi);
    std::vector<char> del(t, 0);
    for (int k : ks) {
        if (k < 0 || k >= t) throw std::out_of_range("delete_gadgets: bad magic index");
        if (blk[k] < 0 || !is_t_like(msi.magic_blocks[blk[k]].kind))
            throw std::logic_error("delete_gadgets: magic qubit " + std::to_string(k) +
                                   " is not a T/T-dagger gadget (use reduce_blocks)");
        del[k] = 1;
    }
    std::vector<int> new_index(t, -1);
    int nt = 0;
    for (int k = 0; k < t; ++k) if (!del[k]) new_index[k] = nt++;
    const int n_del = t - nt;

    auto renumber = [&](std::string line) {
        for (const std::string reg : {"q_magic[", "c_magic["}) {
            size_t pos = 0;
            while ((pos = line.find(reg, pos)) != std::string::npos) {
                const size_t lb = pos + reg.size() - 1;
                const size_t rb = line.find(']', lb);
                const int k = std::stoi(line.substr(lb + 1, rb - lb - 1));
                const std::string rep = std::to_string(new_index.at(k));
                line.replace(lb + 1, rb - lb - 1, rep);
                pos = lb + 1 + rep.size();
            }
        }
        return line;
    };
    auto mentions_deleted = [&](const std::string& line) {
        for (const std::string reg : {"q_magic[", "c_magic["}) {
            size_t pos = 0;
            while ((pos = line.find(reg, pos)) != std::string::npos) {
                const size_t lb = pos + reg.size() - 1;
                if (del[bracket_int(line, lb)]) return true;
                pos = lb + 1;
            }
        }
        return false;
    };

    MsiResult out = msi;
    out.circuit_list.clear();
    for (const auto& line : msi.circuit_list) {
        if (starts_with(line, "qreg q_magic[")) {
            out.circuit_list.push_back("qreg q_magic[" + std::to_string(nt) + "];\n");
        } else if (starts_with(line, "creg c_magic[")) {
            out.circuit_list.push_back("creg c_magic[" + std::to_string(nt) + "];\n");
        } else if (mentions_deleted(line)) {
            continue;              // gadget CNOT, measure line or correction of a deleted gadget
        } else {
            out.circuit_list.push_back(renumber(line));
        }
    }
    out.t_count = nt;
    out.nr_mmts = msi.nr_mmts - n_del;
    out.n_t = msi.n_t - n_del;
    out.tdg_indices.clear();
    for (int k : msi.tdg_indices) if (!del[k]) out.tdg_indices.push_back(new_index[k]);
    out.magic_blocks.clear();
    for (const auto& b : msi.magic_blocks) {
        if (del[b.first]) continue;
        MagicBlock nb = b;
        nb.first = new_index[b.first];
        out.magic_blocks.push_back(nb);
    }
    return out;
}

MsiResult remove_free_gadgets(const MsiResult& msi, std::vector<int>* removed) {
    MsiResult cur = msi;
    std::vector<int> orig(msi.t_count);
    for (int k = 0; k < msi.t_count; ++k) orig[k] = k;
    std::vector<int> gone;
    std::vector<int> block_qubits;          // free qubits of CS/CCZ blocks (current indices)
    while (true) {
        const auto f = free_gadgets(cur);
        if (f.empty()) break;
        const std::vector<int> blk = block_of_qubit(cur);
        std::vector<int> ft;
        block_qubits.clear();
        for (int k : f)
            (is_t_like(cur.magic_blocks[blk[k]].kind) ? ft : block_qubits).push_back(k);
        if (ft.empty()) break;               // only block qubits left: reduce them below
        std::vector<char> d(cur.t_count, 0);
        for (int k : ft) { d[k] = 1; gone.push_back(orig[k]); }
        std::vector<int> keep;
        for (int k = 0; k < cur.t_count; ++k) if (!d[k]) keep.push_back(orig[k]);
        cur = delete_gadgets(cur, ft);
        orig = std::move(keep);
        block_qubits.clear();
    }
    if (!block_qubits.empty()) cur = reduce_blocks(cur, block_qubits);
    std::sort(gone.begin(), gone.end());
    if (removed) *removed = gone;
    return cur;
}

// [2b S3] Replace CS/CS†/CCZ blocks with free magic qubits by Clifford operations.
// Report §8 / S2 T2: if magic qubit m_i (data wire c_i) passes the rank test, the gate may be
// followed by Z-dephasing of c_i without changing the output law; gate + dephasing =
// "measure Z on c_i, then the gate restricted to the outcome", which is Clifford:
//   CS  (free wire a, other b): S^z on b      CS†: (S†)^z on b
//   CCZ (one free wire):        CZ^z on the other two
//   CCZ (two free wires):       Z^{z z'} on the third
//   all wires free:             nothing (only the measurements)
// The Z measurement uses a fresh stabilizer-register qubit in |0>:
//   cx q_stab[c_i],q_stab[aux];  measure q_stab[aux] -> c_aux[j];  if(c_aux[j]==1...) <Clifford>;
// It is a q_stab measurement into a non-output register: never post-selected, not an output.
MsiResult reduce_blocks(const MsiResult& msi, const std::vector<int>& qubits) {
    if (qubits.empty()) return msi;
    if (!diagonal_level3_only(msi)) throw TOnlyPathError("--free-gadgets");
    const int q = msi.q_count, t = msi.t_count;
    const std::vector<int> blk = block_of_qubit(msi);
    const int nb = static_cast<int>(msi.magic_blocks.size());
    std::vector<std::vector<int>> free_local(nb);          // per block: free local indices
    for (int k : qubits) {
        if (k < 0 || k >= t || blk[k] < 0) throw std::out_of_range("reduce_blocks: bad index");
        const auto& b = msi.magic_blocks[blk[k]];
        if (is_t_like(b.kind))
            throw std::logic_error("reduce_blocks: T/T-dagger gadget (use delete_gadgets)");
        free_local[blk[k]].push_back(k - b.first);
    }
    std::vector<char> del(t, 0), reduced(nb, 0);
    for (int i = 0; i < nb; ++i) {
        if (free_local[i].empty()) continue;
        std::sort(free_local[i].begin(), free_local[i].end());
        free_local[i].erase(std::unique(free_local[i].begin(), free_local[i].end()),
                            free_local[i].end());
        reduced[i] = 1;
        for (int j = 0; j < msi.magic_blocks[i].size; ++j) del[msi.magic_blocks[i].first + j] = 1;
    }
    std::vector<int> new_index(t, -1);
    int nt = 0;
    for (int k = 0; k < t; ++k) if (!del[k]) new_index[k] = nt++;

    // data wire of every magic qubit (from its gadget CNOT)
    std::vector<int> wire(t, -1);
    for (const auto& l : msi.circuit_list)
        if (starts_with(l, "cx q_stab[") && l.find("q_magic[") != std::string::npos) {
            const size_t c1 = l.find('[');
            const size_t c2 = l.find('[', l.find("q_magic"));
            wire.at(bracket_int(l, c2)) = bracket_int(l, c1);
        }

    auto magic_refs = [&](const std::string& line) {
        std::vector<int> r;
        for (const std::string reg : {"q_magic[", "c_magic["}) {
            size_t pos = 0;
            while ((pos = line.find(reg, pos)) != std::string::npos) {
                const size_t lb = pos + reg.size() - 1;
                r.push_back(bracket_int(line, lb));
                pos = lb + 1;
            }
        }
        return r;
    };
    auto renumber = [&](std::string line) {
        for (const std::string reg : {"q_magic[", "c_magic["}) {
            size_t pos = 0;
            while ((pos = line.find(reg, pos)) != std::string::npos) {
                const size_t lb = pos + reg.size() - 1;
                const size_t rb = line.find(']', lb);
                const int k = std::stoi(line.substr(lb + 1, rb - lb - 1));
                const std::string rep = std::to_string(new_index.at(k));
                line.replace(lb + 1, rb - lb - 1, rep);
                pos = lb + 1 + rep.size();
            }
        }
        return line;
    };
    auto qs = [](int i) { return "q_stab[" + std::to_string(i) + "]"; };

    int n_aux = 0;
    std::vector<char> emitted(nb, 0);
    std::vector<std::string> out_lines;
    int removed_qubits = 0, n_cs_red = 0, n_ccz_red = 0, n_meas_removed = 0;
    for (const auto& line : msi.circuit_list) {
        if (starts_with(line, "qreg q_magic[")) {
            out_lines.push_back("qreg q_magic[" + std::to_string(nt) + "];\n");
            continue;
        }
        if (starts_with(line, "creg c_magic[")) {
            out_lines.push_back("creg c_magic[" + std::to_string(nt) + "];\n");
            continue;
        }
        const auto refs = magic_refs(line);
        int hit = -1;
        for (int k : refs) if (del[k]) { hit = blk[k]; break; }
        if (hit < 0) { out_lines.push_back(renumber(line)); continue; }
        if (starts_with(line, "measure ")) ++n_meas_removed;
        if (emitted[hit]) continue;         // later line of a block already replaced
        // First line of a reduced block (its first gadget CNOT): emit the replacement here.
        // The block's wires are untouched between its CNOTs and its last correction.
        emitted[hit] = 1;
        const MagicBlock& b = msi.magic_blocks[hit];
        std::vector<int> w(b.size);
        for (int j = 0; j < b.size; ++j) w[j] = wire.at(b.first + j);
        std::vector<int> aux_bits;
        for (int j : free_local[hit]) {
            out_lines.push_back("cx " + qs(w[j]) + "," + qs(q + n_aux) + ";\n");
            out_lines.push_back("measure " + qs(q + n_aux) + " -> c_aux[" + std::to_string(n_aux) +
                                "];\n");
            aux_bits.push_back(n_aux++);
        }
        std::string cond = "if(";
        for (size_t i = 0; i < aux_bits.size(); ++i)
            cond += (i ? "&&" : "") + std::string("c_aux[") + std::to_string(aux_bits[i]) + "]==1";
        cond += ") ";
        std::vector<int> rest;
        for (int j = 0; j < b.size; ++j)
            if (!std::binary_search(free_local[hit].begin(), free_local[hit].end(), j))
                rest.push_back(w[j]);
        std::vector<std::string> gates;
        if ((b.kind == GadgetKind::CS || b.kind == GadgetKind::CSdg) && rest.size() == 1) {
            const int ns = b.kind == GadgetKind::CS ? 1 : 3;          // S or S† = S^3
            for (int i = 0; i < ns; ++i) gates.push_back("s " + qs(rest[0]));
        } else if (b.kind == GadgetKind::CCZ && rest.size() == 2) {   // CZ = H_b CX_ab H_b
            gates.push_back("h " + qs(rest[1]));
            gates.push_back("cx " + qs(rest[0]) + "," + qs(rest[1]));
            gates.push_back("h " + qs(rest[1]));
        } else if (b.kind == GadgetKind::CCZ && rest.size() == 1) {   // Z = S^2
            gates.push_back("s " + qs(rest[0]));
            gates.push_back("s " + qs(rest[0]));
        } else if (!rest.empty()) {
            throw std::logic_error("reduce_blocks: unexpected block kind/size");
        }
        for (const auto& g : gates) out_lines.push_back(cond + g + ";\n");
        removed_qubits += b.size;
        (b.kind == GadgetKind::CCZ ? n_ccz_red : n_cs_red)++;
    }
    // registers: q_stab grows by the auxiliary qubits; new classical register c_aux
    std::vector<std::string> final_lines;
    bool creg_done = false;
    for (const auto& l : out_lines) {
        if (starts_with(l, "qreg q_stab[")) {
            final_lines.push_back("qreg q_stab[" + std::to_string(q + n_aux) + "];\n");
            continue;
        }
        final_lines.push_back(l);
        if (!creg_done && n_aux > 0 &&
            (starts_with(l, "creg c_magic[") ||
             (starts_with(l, "creg c_stab[") && t == removed_qubits))) {
            final_lines.push_back("creg c_aux[" + std::to_string(n_aux) + "];\n");
            creg_done = true;
        }
    }
    if (n_aux > 0 && !creg_done) {      // no c_magic declaration: put it after the last creg
        for (size_t i = final_lines.size(); i-- > 0;)
            if (starts_with(final_lines[i], "creg ")) {
                final_lines.insert(final_lines.begin() + i + 1,
                                   "creg c_aux[" + std::to_string(n_aux) + "];\n");
                creg_done = true;
                break;
            }
        if (!creg_done) throw std::logic_error("reduce_blocks: no creg line");
    }

    MsiResult out = msi;
    out.circuit_list = std::move(final_lines);
    out.q_count = q + n_aux;
    out.t_count = nt;
    out.nr_mmts = msi.nr_mmts - n_meas_removed + n_aux;
    out.n_cs = msi.n_cs - n_cs_red;
    out.n_ccz = msi.n_ccz - n_ccz_red;
    out.n_aux = msi.n_aux + n_aux;
    out.free_blocks = msi.free_blocks + n_cs_red + n_ccz_red;
    out.free_block_qubits = msi.free_block_qubits + removed_qubits;
    out.tdg_indices.clear();
    for (int k : msi.tdg_indices) if (!del[k]) out.tdg_indices.push_back(new_index[k]);
    out.magic_blocks.clear();
    for (int i = 0; i < nb; ++i) {
        if (reduced[i]) continue;
        MagicBlock nbk = msi.magic_blocks[i];
        nbk.first = new_index[nbk.first];
        out.magic_blocks.push_back(nbk);
    }
    return out;
}
