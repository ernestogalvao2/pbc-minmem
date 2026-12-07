// phase_poly.cpp — Phase polynomial optimization with CNOT re-synthesis.
// [OPT FORK] See phase_poly.h for overview.

#include "phase_poly.h"

#include <algorithm>
#include <cassert>
#include <string>
#include <utility>
#include <vector>

// ---------- helpers (file-local, shared with t_opt.cpp) ----------

static bool sw(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

static int parse_qubit(const std::string& line) {
    auto lb = line.find('[');
    auto rb = line.find(']', lb);
    return std::stoi(line.substr(lb + 1, rb - lb - 1));
}

static std::pair<int, int> parse_cx(const std::string& line) {
    auto lb1 = line.find('[');
    auto rb1 = line.find(']', lb1);
    int ctrl = std::stoi(line.substr(lb1 + 1, rb1 - lb1 - 1));
    auto lb2 = line.find('[', rb1);
    auto rb2 = line.find(']', lb2);
    int tgt = std::stoi(line.substr(lb2 + 1, rb2 - lb2 - 1));
    return {ctrl, tgt};
}

// Classify gate type for region segmentation.
enum class PPGate { H, S, T, TDG, CX, MEASURE, BARRIER, OTHER };

static PPGate pp_classify(const std::string& line) {
    if (sw(line, "h "))       return PPGate::H;
    if (sw(line, "s "))       return PPGate::S;
    if (sw(line, "t "))       return PPGate::T;
    if (sw(line, "tdg "))     return PPGate::TDG;
    if (sw(line, "cx "))      return PPGate::CX;
    if (sw(line, "measure ")) return PPGate::MEASURE;
    if (sw(line, "barrier"))  return PPGate::BARRIER;
    return PPGate::OTHER;
}

// Emit the minimal gate sequence for a phase exponent (mod 8) on qubit q.
static void emit_phase(int q, int exponent, std::vector<std::string>& out) {
    exponent = ((exponent % 8) + 8) % 8;
    if (exponent == 0) return;

    std::string qs = "q_stab[" + std::to_string(q) + "];\n";

    if (exponent == 7) {
        out.push_back("tdg " + qs);
        return;
    }
    int num_s = exponent / 2;
    int leftover = exponent % 2;
    for (int i = 0; i < num_s; ++i)
        out.push_back("s " + qs);
    if (leftover)
        out.push_back("t " + qs);
}

// =====================================================================
// BitVec
// =====================================================================

BitVec BitVec::basis(int n, int i) {
    BitVec v(n);
    v.bits[i] = 1;
    return v;
}

void BitVec::normalize() {
    while (!bits.empty() && bits.back() == 0)
        bits.pop_back();
}

BitVec BitVec::operator^(const BitVec& other) const {
    BitVec result;
    int maxsz = std::max(size(), other.size());
    result.bits.resize(maxsz, 0);
    for (int i = 0; i < size(); ++i)
        result.bits[i] = bits[i];
    for (int i = 0; i < other.size(); ++i)
        result.bits[i] ^= other.bits[i];
    result.normalize();
    return result;
}

BitVec& BitVec::operator^=(const BitVec& other) {
    if (other.size() > size())
        bits.resize(other.size(), 0);
    for (int i = 0; i < other.size(); ++i)
        bits[i] ^= other.bits[i];
    normalize();
    return *this;
}

bool BitVec::operator==(const BitVec& other) const {
    // After normalization, equal iff same bits vector.
    // Handle different sizes: trailing zeros are stripped by normalize.
    int minlen = std::min(size(), other.size());
    for (int i = 0; i < minlen; ++i)
        if (bits[i] != other.bits[i]) return false;
    // Any remaining bits in the longer vector must be 0.
    for (int i = minlen; i < size(); ++i)
        if (bits[i] != 0) return false;
    for (int i = minlen; i < other.size(); ++i)
        if (other.bits[i] != 0) return false;
    return true;
}

bool BitVec::operator<(const BitVec& other) const {
    int maxlen = std::max(size(), other.size());
    for (int i = 0; i < maxlen; ++i) {
        uint8_t a = (i < size()) ? bits[i] : 0;
        uint8_t b = (i < other.size()) ? other.bits[i] : 0;
        if (a != b) return a < b;
    }
    return false;  // equal
}

int BitVec::weight() const {
    int w = 0;
    for (auto b : bits) w += b;
    return w;
}

bool BitVec::is_zero() const {
    for (auto b : bits) if (b) return false;
    return true;
}

std::size_t BitVecHash::operator()(const BitVec& v) const {
    std::size_t h = 0;
    for (int i = 0; i < v.size(); ++i)
        if (v[i]) h ^= std::hash<int>()(i) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
}

// =====================================================================
// GF2Matrix
// =====================================================================

GF2Matrix GF2Matrix::identity(int n) {
    GF2Matrix m;
    m.rows.resize(n);
    for (int i = 0; i < n; ++i)
        m.rows[i] = BitVec::basis(n, i);
    return m;
}

void GF2Matrix::apply_cx(int ctrl, int tgt) {
    rows[tgt] ^= rows[ctrl];
}

std::vector<std::pair<int,int>> GF2Matrix::synthesize_cnots() const {
    // Gaussian elimination: reduce *this* to identity via row operations,
    // then reverse the operation list.
    //
    // Each row op row[tgt] ^= row[ctrl] is its own inverse (XOR is involutory).
    // If ops O1, O2, ..., Ok transform target → identity, then
    // Ok, Ok-1, ..., O1 (reversed) transform identity → target.

    int n = dim();
    if (n == 0) return {};

    // Helper to access a bit safely (out-of-range = 0).
    auto getbit = [](const BitVec& row, int col) -> uint8_t {
        return (col < row.size()) ? row[col] : 0;
    };

    GF2Matrix work = *this;
    std::vector<std::pair<int,int>> ops;

    // Forward elimination: for each column col, create a pivot at row col.
    for (int col = 0; col < n; ++col) {
        // Find pivot: first row >= col with a 1 in column col.
        int pivot = -1;
        for (int r = col; r < n; ++r) {
            if (getbit(work.rows[r], col)) {
                pivot = r;
                break;
            }
        }
        if (pivot < 0) continue;  // shouldn't happen for invertible matrix

        // Swap pivot row to position col using 3 row-XORs.
        if (pivot != col) {
            // row[col] ^= row[pivot]; row[pivot] ^= row[col]; row[col] ^= row[pivot]
            work.apply_cx(pivot, col); ops.push_back({pivot, col});
            work.apply_cx(col, pivot); ops.push_back({col, pivot});
            work.apply_cx(pivot, col); ops.push_back({pivot, col});
        }

        // Eliminate all other 1s in column col.
        for (int r = 0; r < n; ++r) {
            if (r != col && getbit(work.rows[r], col)) {
                work.apply_cx(col, r);
                ops.push_back({col, r});
            }
        }
    }

    // work is now identity. Reverse ops to get I → target.
    std::reverse(ops.begin(), ops.end());
    return ops;
}

// =====================================================================
// PhasePolynomial
// =====================================================================

void PhasePolynomial::add_term(const BitVec& f, int exp) {
    if (f.is_zero()) return;  // constant phase, ignore
    auto& e = terms[f];
    e = ((e + exp) % 8 + 8) % 8;
}

void PhasePolynomial::cleanup() {
    for (auto it = terms.begin(); it != terms.end(); ) {
        it->second = ((it->second % 8) + 8) % 8;
        if (it->second == 0)
            it = terms.erase(it);
        else
            ++it;
    }
}

int PhasePolynomial::t_count() const {
    int count = 0;
    for (const auto& [f, exp] : terms) {
        int e = ((exp % 8) + 8) % 8;
        if (e % 2 != 0) ++count;  // odd exponent requires T or Tdg
    }
    return count;
}

// =====================================================================
// Region extraction
// =====================================================================

std::vector<CnotRegion> extract_regions(
        const std::vector<std::string>& circuit_list, int num_qubits) {
    std::vector<CnotRegion> regions;
    if (num_qubits == 0) return regions;

    // State for the current region being built.
    bool in_region = false;
    CnotRegion current;
    GF2Matrix cur_map;

    auto start_region = [&](int idx) {
        in_region = true;
        current = CnotRegion();
        current.start_idx = idx;
        current.num_qubits = num_qubits;
        current.original_t_count = 0;
        current.original_s_count = 0;
        cur_map = GF2Matrix::identity(num_qubits);
    };

    auto end_region = [&](int end_idx) {
        if (!in_region) return;
        current.end_idx = end_idx;
        current.linear_map = cur_map;
        current.phases.cleanup();
        // Only store non-trivial regions (has at least one gate).
        if (current.end_idx > current.start_idx)
            regions.push_back(std::move(current));
        in_region = false;
    };

    for (int i = 0; i < static_cast<int>(circuit_list.size()); ++i) {
        const auto& line = circuit_list[i];
        PPGate gt = pp_classify(line);

        switch (gt) {
        case PPGate::CX: {
            if (!in_region) start_region(i);
            auto [ctrl, tgt] = parse_cx(line);
            cur_map.apply_cx(ctrl, tgt);
            break;
        }
        case PPGate::T: {
            if (!in_region) start_region(i);
            int q = parse_qubit(line);
            // The phase term's linear function is the current function of qubit q.
            BitVec func = cur_map.rows[q];
            func.normalize();
            current.phases.add_term(func, 1);
            current.original_t_count++;
            break;
        }
        case PPGate::TDG: {
            if (!in_region) start_region(i);
            int q = parse_qubit(line);
            BitVec func = cur_map.rows[q];
            func.normalize();
            current.phases.add_term(func, 7);  // -1 mod 8 = 7
            current.original_t_count++;
            break;
        }
        case PPGate::S: {
            if (!in_region) start_region(i);
            int q = parse_qubit(line);
            BitVec func = cur_map.rows[q];
            func.normalize();
            current.phases.add_term(func, 2);  // S = T^2
            current.original_s_count++;
            break;
        }
        case PPGate::H:
        case PPGate::MEASURE:
        case PPGate::BARRIER:
            // These break the CNOT+T+S region.
            end_region(i);
            break;

        case PPGate::OTHER:
            // Header lines (OPENQASM, qreg, creg, include, if) don't
            // start or break regions. If we're in a region and see an
            // unknown gate type that acts on qubits, we should break.
            // For safety, check if it looks like a gate (contains '[').
            if (in_region && line.find('[') != std::string::npos &&
                !sw(line, "qreg ") && !sw(line, "creg ") &&
                !sw(line, "include ") && !sw(line, "OPENQASM") &&
                !sw(line, "if(")) {
                // Unknown gate — break the region.
                end_region(i);
            }
            break;
        }
    }

    // Close any open region at end of circuit.
    end_region(static_cast<int>(circuit_list.size()));

    return regions;
}

// =====================================================================
// Re-synthesis
// =====================================================================

// Helper: format a CX gate string.
static std::string cx_str(int ctrl, int tgt) {
    return "cx q_stab[" + std::to_string(ctrl) +
           "],q_stab[" + std::to_string(tgt) + "];\n";
}

std::vector<std::string> resynthesize_region(const CnotRegion& region) {
    std::vector<std::string> out;

    // Step 1: Emit each phase term via compute-apply-uncompute.
    // Working matrix W stays at identity throughout (each compute is undone).
    for (const auto& [f, exp] : region.phases.terms) {
        int e = ((exp % 8) + 8) % 8;
        if (e == 0) continue;

        // Pick a target qubit q where f[q] = 1.
        int q = -1;
        for (int i = 0; i < f.size(); ++i) {
            if (f[i]) { q = i; break; }
        }
        if (q < 0) continue;  // zero function — shouldn't reach here

        // Collect helper qubits: other bits of f that are 1.
        std::vector<int> helpers;
        for (int i = 0; i < f.size(); ++i) {
            if (i != q && f[i]) helpers.push_back(i);
        }

        // Compute: CX from helpers into q → row[q] becomes f.
        for (int h : helpers)
            out.push_back(cx_str(h, q));

        // Apply phase on qubit q.
        emit_phase(q, e, out);

        // Uncompute: reverse CX to restore row[q] = e_q.
        for (int i = static_cast<int>(helpers.size()) - 1; i >= 0; --i)
            out.push_back(cx_str(helpers[i], q));
    }

    // Step 2: Synthesize the overall linear map (CX sequence: I → linear_map).
    auto cx_ops = region.linear_map.synthesize_cnots();
    for (auto [c, t] : cx_ops)
        out.push_back(cx_str(c, t));

    return out;
}

// =====================================================================
// Top-level optimizer
// =====================================================================

int optimize_phase_poly(std::vector<std::string>& circuit_list, int& t_count) {
    // Determine qubit count from qreg declaration.
    int num_qubits = 0;
    for (const auto& line : circuit_list) {
        if (sw(line, "qreg ")) {
            auto lb = line.find('[');
            auto rb = line.find(']', lb);
            num_qubits = std::stoi(line.substr(lb + 1, rb - lb - 1));
            break;
        }
    }
    if (num_qubits == 0) return 0;

    auto regions = extract_regions(circuit_list, num_qubits);
    if (regions.empty()) return 0;

    // Build output by replacing regions with re-synthesized versions when beneficial.
    std::vector<std::string> result;
    result.reserve(circuit_list.size());

    int pos = 0;  // current position in original circuit

    for (const auto& region : regions) {
        // Copy non-region gates before this region.
        for (int i = pos; i < region.start_idx; ++i)
            result.push_back(circuit_list[i]);

        // Re-synthesize the region.
        auto resyn = resynthesize_region(region);

        // Count T/Tdg in re-synthesized version.
        int new_t = 0;
        for (const auto& line : resyn) {
            if (sw(line, "t ") || sw(line, "tdg "))
                ++new_t;
        }

        if (new_t < region.original_t_count) {
            // Re-synthesis reduces T-count — use it.
            for (auto& line : resyn)
                result.push_back(std::move(line));
        } else {
            // No improvement — keep original gates.
            for (int i = region.start_idx; i < region.end_idx; ++i)
                result.push_back(circuit_list[i]);
        }

        pos = region.end_idx;
    }

    // Copy remaining gates after last region.
    for (int i = pos; i < static_cast<int>(circuit_list.size()); ++i)
        result.push_back(circuit_list[i]);

    // Recount T gates in full circuit.
    int new_total_t = 0;
    for (const auto& line : result) {
        if (sw(line, "t ") || sw(line, "tdg "))
            ++new_total_t;
    }

    int old_t = t_count;
    t_count = new_total_t;
    circuit_list = std::move(result);
    return old_t - new_total_t;
}
