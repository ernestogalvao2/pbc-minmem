// pbc_compiler.cpp — PBC compilation loop, greedy optimizer, dummy simulator.
// Originally a faithful port of c_and_c.py (F.C.R. Peres): find_new_Pauli,
// greedy, compiling, qu_computing (dummy), run_pbc.
// [OPT FORK] Forked from ../PBC_cpp/ for algorithmic experimentation.

#include "pbc_compiler.h"
#include "compact_tableau.h"
#include "hybrid_decomp.h"
#include "onewqc.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

// ---------- helpers ----------

static bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

// ---------- shared driver helpers [review 2026-12-05] ----------

// [bug 6] See pbc_compiler.h.  The expression is the one the three Task-2 drivers used
// (same operations in the same order: sample counts unchanged).
int64_t hoeffding_samples(double l1_squared, double precision, double confidence_level) {
    if (!(precision > 0.0))
        throw std::invalid_argument("precision must be positive (additive error), not " +
                                    std::to_string(precision));
    if (!(confidence_level > 0.0 && confidence_level < 1.0))
        throw std::invalid_argument("confidence must lie strictly between 0 and 1, not " +
                                    std::to_string(confidence_level));
    if (!(l1_squared > 0.0) || !std::isfinite(l1_squared))
        throw std::invalid_argument("hoeffding_samples: l1^2 must be positive and finite");
    const double fail_prob = 1.0 - confidence_level;
    const double k_const = std::log(2.0 / fail_prob) / 2.0;
    const double raw = std::ceil(k_const * l1_squared / (precision * precision));
    if (!(raw <= static_cast<double>(HYBRID_MAX_SAMPLES))) {     // also inf / NaN
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.3g", raw);
        throw std::overflow_error(
            "the Hoeffding bound asks for " + std::string(buf) + " samples, more than the " +
            std::to_string(HYBRID_MAX_SAMPLES) + " this code can index: use fewer virtual gadgets "
            "(sample count grows as l1^2 = " + std::to_string(l1_squared) + ") or a larger --precision");
    }
    return static_cast<int64_t>(raw);
}

// [bug 7 / Session 6] Dynamic atomic chunk work-stealing across workers.
// Eliminates straggler imbalance on heterogeneous P/E cores (Apple Silicon,
// Intel hybrid) and variable-cost RUS / Task 2 adaptive shots on HPC nodes.
void run_in_blocks_indexed(int total, int num_threads, const std::function<void(int, int)>& item) {
    const int nthreads = std::max(1, std::min(num_threads, total));
    if (nthreads <= 1) {
        for (int i = 0; i < total; ++i) item(0, i);
        return;
    }
    std::exception_ptr first_err;
    std::mutex err_mtx;
    std::atomic<bool> stop{false};
    std::atomic<int> next_idx{0};
    const int chunk = std::max(1, std::min(32, total / (nthreads * 8)));
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    auto join_all = [&]() { for (auto& th : threads) if (th.joinable()) th.join(); };

    try {
        for (int t = 0; t < nthreads; ++t) {
            threads.emplace_back([&, t]() {
                try {
                    while (!stop.load(std::memory_order_relaxed)) {
                        const int start = next_idx.fetch_add(chunk, std::memory_order_relaxed);
                        if (start >= total) break;
                        const int end = std::min(total, start + chunk);
                        for (int i = start; i < end && !stop.load(std::memory_order_relaxed); ++i)
                            item(t, i);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!first_err) first_err = std::current_exception();
                    stop.store(true, std::memory_order_relaxed);
                }
            });
        }
    } catch (...) {                       // a thread could not be started
        stop.store(true, std::memory_order_relaxed);
        join_all();
        throw;
    }
    join_all();
    if (first_err) std::rethrow_exception(first_err);
}

void run_in_blocks(int total, int num_threads, const std::function<void(int)>& item) {
    run_in_blocks_indexed(total, num_threads, [&](int /*tid*/, int i) { item(i); });
}

// Sum of Y-indicator entries on magic qubits (for tie-breaking in greedy).
static int y_count(const PauliOperator& op, int q_count, int t_count) {
    int count = 0;
    for (int i = q_count; i < q_count + t_count; ++i) {
        // Y iff x=1 and z=1; but the heuristic in Python sums
        // x[q_count..q_count+t_count] + z[2*q_count+t_count..2*q_count+2*t_count]
        // which is the total number of non-I entries (X or Z or Y each add 1 or 2).
        count += op.bin_vec[i];
    }
    // Z bits of the magic qubits: positions nn + q_count + j.  Until the external review of
    // 2026-12-05 (bug 1) this loop ran over [2q + t, 2q + 2t) capped at nn, that is never: the
    // starting Pauli of greedy() was scored by its X bits only, a value no candidate of equal
    // weight could beat, so the tie-break never replaced the starting Pauli.
    const int nn = op.n();
    for (int i = nn + q_count; i < nn + q_count + t_count; ++i) {
        count += op.bin_vec[i];
    }
    return count;
}

// ---------- find_new_Pauli ----------

PauliOperator find_new_Pauli(std::vector<std::string>& circuit_list,
                             int q_count, int t_count) {
    return find_new_Pauli(circuit_list, q_count, t_count, nullptr);
}

bool has_measure_line(const std::vector<std::string>& circuit_list) {
    for (const auto& line : circuit_list)
        if (starts_with(line, "measure ")) return true;
    return false;
}

PauliOperator find_new_Pauli(std::vector<std::string>& circuit_list,
                             int q_count, int t_count, MeasureInfo* info) {
    int total = q_count + t_count;
    std::vector<uint8_t> bin_vec(2 * total + 1, 0);

    int measure_index = -1;
    for (int idx = 0; idx < static_cast<int>(circuit_list.size()); ++idx) {
        const auto& line = circuit_list[idx];
        if (starts_with(line, "measure ")) {
            // parse "measure q_stab[i] -> c_stab[j];" or "measure q_magic[i] -> ..."
            auto lb = line.find('[');
            auto rb = line.find(']', lb);
            if (lb == std::string::npos || rb == std::string::npos)
                throw std::runtime_error("find_new_Pauli: malformed measure line: " + line);
            int i = std::stoi(line.substr(lb + 1, rb - lb - 1));

            // register name between "measure " and "["
            auto sp = line.find(' ');
            std::string reg = line.substr(sp + 1, lb - sp - 1);

            if (reg == "q_stab") {
                if (i < 0 || i >= q_count)
                    throw std::out_of_range("find_new_Pauli: q_stab index out of range: " + std::to_string(i));
                bin_vec.at(static_cast<size_t>(i + total)) = 1;  // Z on stabilizer qubit i
            } else if (reg == "q_magic") {
                if (i < 0 || i >= t_count)
                    throw std::out_of_range("find_new_Pauli: q_magic index out of range: " + std::to_string(i));
                bin_vec.at(static_cast<size_t>(i + 2 * q_count + t_count)) = 1;  // Z on magic qubit i
            } else {
                throw std::runtime_error("find_new_Pauli: unknown register '" + reg + "'");
            }

            if (info) {                  // [M5]
                info->magic = (reg == "q_magic");
                auto arrow = line.find("-> ");
                auto semi = line.find(';', arrow == std::string::npos ? 0 : arrow);
                info->cbit = arrow == std::string::npos ? std::string()
                                                        : line.substr(arrow + 3, semi - arrow - 3);
                info->output = starts_with(info->cbit, "c_stab[");   // [item 1]
                info->line = idx;
            }

            measure_index = idx;
            circuit_list[idx] = "";  // blank the consumed line
            break;
        }
    }
    assert(measure_index >= 0);

    PauliOperator Pauli(bin_vec);

    // Collect gate sequence before the measurement (in circuit order).
    std::vector<std::string> gate_sequence;
    for (int idx = 0; idx < measure_index; ++idx) {
        const auto& line = circuit_list[idx];
        if (starts_with(line, "h ") || starts_with(line, "s ") ||
            starts_with(line, "cx ") || starts_with(line, "v ")) {
            gate_sequence.push_back(line);
        }
    }

    // Reverse to propagate right-to-left through the Heisenberg picture.
    std::reverse(gate_sequence.begin(), gate_sequence.end());
    Pauli.gen_update(gate_sequence, q_count);

    return Pauli;
}

// ---------- find_targeted_Pauli ----------

PauliOperator find_targeted_Pauli(std::vector<std::string>& circuit_list,
                                  int q_count, int t_count,
                                  const std::string& target_measure_line) {
    int total = q_count + t_count;
    std::vector<uint8_t> bin_vec(2 * total + 1, 0);

    // Find the target measurement line by string match.
    int measure_index = -1;
    for (int idx = 0; idx < static_cast<int>(circuit_list.size()); ++idx) {
        if (circuit_list[idx] == target_measure_line) {
            const auto& line = circuit_list[idx];
            auto lb = line.find('[');
            auto rb = line.find(']', lb);
            int i = std::stoi(line.substr(lb + 1, rb - lb - 1));

            auto sp = line.find(' ');
            std::string reg = line.substr(sp + 1, lb - sp - 1);

            if (reg == "q_stab") {
                bin_vec[i + total] = 1;  // Z on stabilizer qubit i
            } else if (reg == "q_magic") {
                bin_vec[i + 2 * q_count + t_count] = 1;  // Z on magic qubit i
            }

            measure_index = idx;
            circuit_list[idx] = "";  // blank the consumed line
            break;
        }
    }
    assert(measure_index >= 0);

    PauliOperator Pauli(bin_vec);

    // Collect gate sequence before the measurement (in circuit order).
    std::vector<std::string> gate_sequence;
    for (int idx = 0; idx < measure_index; ++idx) {
        const auto& line = circuit_list[idx];
        if (starts_with(line, "h ") || starts_with(line, "s ") ||
            starts_with(line, "cx ") || starts_with(line, "v ")) {
            gate_sequence.push_back(line);
        }
    }

    // Reverse to propagate right-to-left through the Heisenberg picture.
    std::reverse(gate_sequence.begin(), gate_sequence.end());
    Pauli.gen_update(gate_sequence, q_count);

    return Pauli;
}

// ---------- [P3.1] packed magic-Pauli helpers ----------

namespace {

inline int packed_g_sum(const uint64_t* ax, const uint64_t* az,
                        const uint64_t* bx, const uint64_t* bz, int wm) {
    int plus = 0, minus = 0;
    for (int w = 0; w < wm; ++w) {
        const uint64_t x1 = ax[w], z1 = az[w], x2 = bx[w], z2 = bz[w];
        const uint64_t Y1 = x1 & z1, X1 = x1 & ~z1, Z1 = ~x1 & z1;
        const uint64_t Y2 = x2 & z2, X2 = x2 & ~z2, Z2 = ~x2 & z2;
        plus  += __builtin_popcountll((X1 & Y2) | (Y1 & Z2) | (Z1 & X2));
        minus += __builtin_popcountll((X1 & Z2) | (Y1 & X2) | (Z1 & Y2));
    }
    return plus - minus;
}

inline void pack_magic_from_binvec(const uint8_t* bv, int q_count, int t_count,
                                   int nn, uint64_t* mx, uint64_t* mz, int wm) {
    std::fill_n(mx, wm, uint64_t(0));
    std::fill_n(mz, wm, uint64_t(0));
    for (int j = 0; j < t_count; ++j) {
        if (bv[q_count + j])      mx[j >> 6] |= uint64_t(1) << (j & 63);
        if (bv[nn + q_count + j]) mz[j >> 6] |= uint64_t(1) << (j & 63);
    }
}

void sync_packed_pipc(PbcStateMbqc& state) {
    const int q_count = state.q_count;
    const int t_count = state.t_count;
    const int nn = q_count + t_count;
    const int wm = (t_count + 63) / 64;
    const int n_magic = std::max(0, static_cast<int>(state.pipc_Paulis.size()) - q_count);
    state.packed_wm = wm;
    state.packed_pipc_x.assign(static_cast<size_t>(n_magic) * wm, 0);
    state.packed_pipc_z.assign(static_cast<size_t>(n_magic) * wm, 0);
    state.packed_pipc_sign.resize(n_magic);
    for (int k = 0; k < n_magic; ++k) {
        const auto& bv = state.pipc_Paulis[q_count + k].bin_vec;
        pack_magic_from_binvec(bv.data(), q_count, t_count, nn,
                               &state.packed_pipc_x[static_cast<size_t>(k) * wm],
                               &state.packed_pipc_z[static_cast<size_t>(k) * wm], wm);
        state.packed_pipc_sign[k] = bv.back();
    }
}

}  // namespace

// ---------- greedy ----------

PauliOperator greedy(int q_count, int t_count,
                     const std::vector<PauliOperator>& pipc_Paulis,
                     const std::vector<int>& pipc_outcomes,
                     const PauliOperator& current_Pauli,
                     int order) {
    int weight = current_Pauli.magic_weight(q_count);
    int nc = current_Pauli.nr_columns();
    int nn = (nc - 1) / 2;
    PauliOperator fin_op(current_Pauli.bin_vec);

    int n_prev = static_cast<int>(pipc_Paulis.size()) - q_count;
    if (n_prev <= 0 || weight == 0) return fin_op;
    if (order > n_prev) order = n_prev;

    // Tie-breaker: y_count of current best.
    int fin_y = y_count(fin_op, q_count, t_count);

    // [P3.1, 2026-12-05] Bit-pack magic-qubit X/Z halves into 64-bit words so every
    // candidate's (weight, y_count) is evaluated via word XOR + popcnt with zero sign
    // work; full byte-vector multiplication runs ONLY when a strictly better candidate wins.
    const int wm = (t_count + 63) / 64;
    std::vector<uint64_t> cur_mx(wm, 0), cur_mz(wm, 0);
    pack_magic_from_binvec(current_Pauli.bin_vec.data(), q_count, t_count, nn,
                           cur_mx.data(), cur_mz.data(), wm);

    std::vector<uint64_t> prev_mx(static_cast<size_t>(n_prev) * wm, 0);
    std::vector<uint64_t> prev_mz(static_cast<size_t>(n_prev) * wm, 0);
    for (int k = 0; k < n_prev; ++k) {
        pack_magic_from_binvec(pipc_Paulis[q_count + k].bin_vec.data(),
                               q_count, t_count, nn,
                               &prev_mx[static_cast<size_t>(k) * wm],
                               &prev_mz[static_cast<size_t>(k) * wm], wm);
    }
    auto pmx = [&](int k) -> const uint64_t* { return &prev_mx[static_cast<size_t>(k) * wm]; };
    auto pmz = [&](int k) -> const uint64_t* { return &prev_mz[static_cast<size_t>(k) * wm]; };

    // Packed prefix/suffix XORs (magic bits only — exact for weight/y_count screening).
    std::vector<uint64_t> pfx_mx(static_cast<size_t>(n_prev + 1) * wm, 0);
    std::vector<uint64_t> pfx_mz(static_cast<size_t>(n_prev + 1) * wm, 0);
    std::vector<uint64_t> sfx_mx(static_cast<size_t>(n_prev + 1) * wm, 0);
    std::vector<uint64_t> sfx_mz(static_cast<size_t>(n_prev + 1) * wm, 0);
    auto pfx_x = [&](int k) -> uint64_t* { return &pfx_mx[static_cast<size_t>(k) * wm]; };
    auto pfx_z = [&](int k) -> uint64_t* { return &pfx_mz[static_cast<size_t>(k) * wm]; };
    auto sfx_x = [&](int k) -> uint64_t* { return &sfx_mx[static_cast<size_t>(k) * wm]; };
    auto sfx_z = [&](int k) -> uint64_t* { return &sfx_mz[static_cast<size_t>(k) * wm]; };

    for (int k = 0; k < n_prev; ++k) {
        for (int w = 0; w < wm; ++w) {
            pfx_x(k + 1)[w] = pfx_x(k)[w] ^ pmx(k)[w];
            pfx_z(k + 1)[w] = pfx_z(k)[w] ^ pmz(k)[w];
        }
    }
    for (int k = n_prev - 1; k >= 0; --k) {
        for (int w = 0; w < wm; ++w) {
            sfx_x(k)[w] = pmx(k)[w] ^ sfx_x(k + 1)[w];
            sfx_z(k)[w] = pmz(k)[w] ^ sfx_z(k + 1)[w];
        }
    }

    // Fast screening: returns true iff (cw < weight) || (cw == weight && cy < fin_y).
    auto beats_xor1 = [&](const uint64_t* ax, const uint64_t* az, int& cw_out, int& cy_out) -> bool {
        int cw = 0;
        for (int w = 0; w < wm; ++w) {
            cw += __builtin_popcountll((ax[w] ^ cur_mx[w]) | (az[w] ^ cur_mz[w]));
            if (cw > weight) return false;
        }
        int cy = 0;
        for (int w = 0; w < wm; ++w) {
            cy += __builtin_popcountll(ax[w] ^ cur_mx[w]) + __builtin_popcountll(az[w] ^ cur_mz[w]);
        }
        if (cw == weight && cy >= fin_y) return false;
        cw_out = cw;
        cy_out = cy;
        return true;
    };
    auto beats_xor2 = [&](const uint64_t* ax, const uint64_t* az,
                          const uint64_t* bx, const uint64_t* bz,
                          int& cw_out, int& cy_out) -> bool {
        int cw = 0;
        for (int w = 0; w < wm; ++w) {
            const uint64_t cx = ax[w] ^ bx[w] ^ cur_mx[w];
            const uint64_t cz = az[w] ^ bz[w] ^ cur_mz[w];
            cw += __builtin_popcountll(cx | cz);
            if (cw > weight) return false;
        }
        int cy = 0;
        for (int w = 0; w < wm; ++w) {
            const uint64_t cx = ax[w] ^ bx[w] ^ cur_mx[w];
            const uint64_t cz = az[w] ^ bz[w] ^ cur_mz[w];
            cy += __builtin_popcountll(cx) + __builtin_popcountll(cz);
        }
        if (cw == weight && cy >= fin_y) return false;
        cw_out = cw;
        cy_out = cy;
        return true;
    };
    auto beats_xor3 = [&](const uint64_t* ax, const uint64_t* az,
                          const uint64_t* bx, const uint64_t* bz,
                          const uint64_t* gx, const uint64_t* gz,
                          int& cw_out, int& cy_out) -> bool {
        int cw = 0;
        for (int w = 0; w < wm; ++w) {
            const uint64_t cx = ax[w] ^ bx[w] ^ gx[w] ^ cur_mx[w];
            const uint64_t cz = az[w] ^ bz[w] ^ gz[w] ^ cur_mz[w];
            cw += __builtin_popcountll(cx | cz);
            if (cw > weight) return false;
        }
        int cy = 0;
        for (int w = 0; w < wm; ++w) {
            const uint64_t cx = ax[w] ^ bx[w] ^ gx[w] ^ cur_mx[w];
            const uint64_t cz = az[w] ^ bz[w] ^ gz[w] ^ cur_mz[w];
            cy += __builtin_popcountll(cx) + __builtin_popcountll(cz);
        }
        if (cw == weight && cy >= fin_y) return false;
        cw_out = cw;
        cy_out = cy;
        return true;
    };

    // Winning subset specification (materialized ONCE at the end if any candidate improved).
    // Kind: 0 = none, 1 = all, 2 = single(a), 3 = all_but_one(a), 4 = pair(a,b),
    //       5 = all_but_two(a,b), 6 = mask(win_mask).
    int win_kind = 0, win_a = -1, win_b = -1;
    std::vector<bool> win_mask;

    // --- Collect unique combination sizes to enumerate ---
    std::vector<int> sizes;
    sizes.reserve(2 * (order + 1));
    for (int d = 0; d <= order; ++d) {
        if (d >= 1 && d <= n_prev) sizes.push_back(d);
        int c = n_prev - d;
        if (c >= 1 && c <= n_prev) sizes.push_back(c);
    }
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());

    for (int sz : sizes) {
        if (weight == 0) break;
        int cw = 0, cy = 0;

        if (sz == n_prev) {
            if (beats_xor1(pfx_x(n_prev), pfx_z(n_prev), cw, cy)) {
                weight = cw; fin_y = cy; win_kind = 1;
            }
        } else if (sz == 1) {
            for (int k = 0; k < n_prev && weight > 0; ++k) {
                if (beats_xor1(pmx(k), pmz(k), cw, cy)) {
                    weight = cw; fin_y = cy; win_kind = 2; win_a = k;
                }
            }
        } else if (sz == n_prev - 1 && n_prev >= 2) {
            for (int k = 0; k < n_prev && weight > 0; ++k) {
                if (beats_xor2(pfx_x(k), pfx_z(k), sfx_x(k + 1), sfx_z(k + 1), cw, cy)) {
                    weight = cw; fin_y = cy; win_kind = 3; win_a = k;
                }
            }
        } else if (sz == 2) {
            for (int k = 0; k < n_prev - 1 && weight > 0; ++k) {
                const uint64_t* kx = pmx(k);
                const uint64_t* kz = pmz(k);
                for (int l = k + 1; l < n_prev && weight > 0; ++l) {
                    if (beats_xor2(kx, kz, pmx(l), pmz(l), cw, cy)) {
                        weight = cw; fin_y = cy; win_kind = 4; win_a = k; win_b = l;
                    }
                }
            }
        } else if (sz == n_prev - 2 && n_prev >= 3) {
            std::vector<uint64_t> gap_x(wm, 0), gap_z(wm, 0);
            for (int k = 0; k < n_prev - 1 && weight > 0; ++k) {
                std::fill(gap_x.begin(), gap_x.end(), 0);
                std::fill(gap_z.begin(), gap_z.end(), 0);
                for (int l = k + 1; l < n_prev && weight > 0; ++l) {
                    if (beats_xor3(pfx_x(k), pfx_z(k), gap_x.data(), gap_z.data(),
                                   sfx_x(l + 1), sfx_z(l + 1), cw, cy)) {
                        weight = cw; fin_y = cy; win_kind = 5; win_a = k; win_b = l;
                    }
                    const uint64_t* lx = pmx(l);
                    const uint64_t* lz = pmz(l);
                    for (int w = 0; w < wm; ++w) { gap_x[w] ^= lx[w]; gap_z[w] ^= lz[w]; }
                }
            }
        } else {
            std::vector<bool> mask(n_prev, false);
            for (int i = 0; i < sz; ++i) mask[n_prev - 1 - i] = true;
            std::vector<uint64_t> px(wm, 0), pz(wm, 0);
            do {
                std::fill(px.begin(), px.end(), 0);
                std::fill(pz.begin(), pz.end(), 0);
                for (int i = 0; i < n_prev; ++i) {
                    if (mask[i]) {
                        const uint64_t* ix = pmx(i);
                        const uint64_t* iz = pmz(i);
                        for (int w = 0; w < wm; ++w) { px[w] ^= ix[w]; pz[w] ^= iz[w]; }
                    }
                }
                if (beats_xor1(px.data(), pz.data(), cw, cy)) {
                    weight = cw; fin_y = cy; win_kind = 6; win_mask = mask;
                    if (weight == 0) break;
                }
            } while (std::next_permutation(mask.begin(), mask.end()));
        }
    }

    if (win_kind == 0) return fin_op;

    // Materialize exact product of the winning subset (exact same order as byte path).
    std::vector<uint8_t> prod_buf(nc, 0), tmp_buf(nc, 0);
    int outcome = 0;
    auto mul_k = [&](int k) {
        pauli_mult_into(q_count, prod_buf.data(), pipc_Paulis[q_count + k].bin_vec.data(),
                        tmp_buf.data(), nc);
        std::swap(prod_buf, tmp_buf);
        outcome = (outcome + pipc_outcomes[q_count + k]) & 1;
    };
    if (win_kind == 1) {
        for (int k = 0; k < n_prev; ++k) mul_k(k);
    } else if (win_kind == 2) {
        mul_k(win_a);
    } else if (win_kind == 3) {
        for (int k = 0; k < n_prev; ++k) if (k != win_a) mul_k(k);
    } else if (win_kind == 4) {
        mul_k(win_a);
        mul_k(win_b);
    } else if (win_kind == 5) {
        for (int k = 0; k < n_prev; ++k) if (k != win_a && k != win_b) mul_k(k);
    } else if (win_kind == 6) {
        for (int k = 0; k < n_prev; ++k) if (win_mask[k]) mul_k(k);
    }
    pauli_mult_into(q_count, prod_buf.data(), current_Pauli.bin_vec.data(),
                    fin_op.bin_vec.data(), nc);
    if (outcome & 1) fin_op.bin_vec.back() ^= 1;
    return fin_op;
}

// ---------- random_greedy ----------

PauliOperator random_greedy(int q_count, int t_count,
                            const std::vector<PauliOperator>& pipc_Paulis,
                            const std::vector<int>& pipc_outcomes,
                            const PauliOperator& current_Pauli,
                            int order,
                            std::mt19937& rng) {
    int weight = current_Pauli.magic_weight(q_count);
    int nc = current_Pauli.nr_columns();
    int nn = (nc - 1) / 2;
    PauliOperator fin_op(current_Pauli.bin_vec);

    int n_prev = static_cast<int>(pipc_Paulis.size()) - q_count;
    if (n_prev <= 0 || weight == 0) return fin_op;

    // Number of random combinations to sample (matches Python).
    int samples;
    if (order == 1)
        samples = 1 + 2 * n_prev;
    else if (order == 2)
        samples = 1 + 2 * n_prev + n_prev * (n_prev - 1);
    else
        return fin_op;  // unsupported order

    int fin_y = y_count(fin_op, q_count, t_count);

    // Persistent pool — shuffled in-place each iteration (no copy needed).
    std::vector<int> pool(n_prev);
    std::iota(pool.begin(), pool.end(), 0);

    std::uniform_int_distribution<int> size_dist(1, n_prev);

    // Pre-allocated scratch buffers.
    std::vector<uint8_t> prod_buf(nc);
    std::vector<uint8_t> cand_buf(nc);
    const uint8_t* cur = current_Pauli.bin_vec.data();

    for (int s = 0; s < samples; ++s) {
        // Random subset of size k in [1, n_prev].
        int k = size_dist(rng);

        // Fisher-Yates partial shuffle in place.
        for (int i = 0; i < k; ++i) {
            std::uniform_int_distribution<int> pick(i, n_prev - 1);
            std::swap(pool[i], pool[pick(rng)]);
        }

        // Compute product of selected Paulis directly into prod_buf.
        std::fill(prod_buf.begin(), prod_buf.end(), 0);
        int outcome = 0;
        for (int i = 0; i < k; ++i) {
            int idx = pool[i];
            outcome = (outcome + pipc_outcomes[q_count + idx]) & 1;
            pauli_mult_into(q_count, prod_buf.data(),
                            pipc_Paulis[q_count + idx].bin_vec.data(),
                            cand_buf.data(), nc);
            std::swap(prod_buf, cand_buf);
        }

        // Evaluate: prod_buf * current_Pauli.
        pauli_mult_into(q_count, prod_buf.data(), cur, cand_buf.data(), nc);
        int cw = 0;
        for (int i = q_count; i < nn; ++i)
            if (cand_buf[i] | cand_buf[i + nn]) ++cw;
        if (cw > weight) continue;
        int cy = 0;
        for (int i = q_count; i < q_count + t_count; ++i) cy += cand_buf[i];
        for (int i = nn + q_count; i < nn + q_count + t_count; ++i)
            cy += cand_buf[i];
        if (cw == weight && cy >= fin_y) continue;
        weight = cw;
        fin_y = cy;
        fin_op.bin_vec.assign(cand_buf.begin(), cand_buf.end());
        if (outcome & 1)
            fin_op.bin_vec.back() ^= 1;
        if (weight == 0) break;
    }

    return fin_op;
}

// ---------- qu_computing (dummy) ----------

int qu_computing_dummy(const PauliOperator& /*current_Pauli*/, std::mt19937& rng) {
    std::uniform_int_distribution<int> coin(0, 1);
    return coin(rng);
}

// ---------- qu_computing (statevector) ----------
// Faithful port of qu_computing() from c_and_c.py.
// Qubit layout in the Statevector:
//   qr[0..t_count-1] = magic qubits  (indices 0..t_count-1)
//   qaux = ancilla qubit             (index t_count, only when t_count > 1)
//
// The Pauli bin_vec layout (n = q_count + t_count):
//   [0..q_count-1]                  = x-part for stabilizer qubits
//   [q_count..q_count+t_count-1]    = x-part for magic qubits
//   [n..n+q_count-1]                = z-part for stabilizer qubits
//   [n+q_count..n+q_count+t_count-1]= z-part for magic qubits
//   [2*n]                           = sign bit

QuComputingResult qu_computing_blocks(int q_count, int t_count,
                                      const PauliOperator& current_Pauli,
                                      std::vector<Statevector::Complex>& state_vector,
                                      const std::vector<MagicBlock>& blocks,
                                      std::mt19937& rng) {
    int n = q_count + t_count;  // half_cols = (nr_columns - 1) / 2

    if (t_count > 1) {
        int total_qubits = t_count + 1;  // magic qubits + ancilla
        int aux = t_count;               // ancilla qubit index

        Statevector sv(total_qubits);

        int depth = 0;

        if (state_vector.empty()) {
            // First run: prepare each magic block's resource state
            // (T: |A⟩ = T|+⟩, T†: |A†⟩ = T†|+⟩; see gadgets.cpp).
            for (const auto& b : blocks)
                prepare_magic_block(sv, b);

            // Depth accounting (matching Python rm_layer logic)
            int x_bit = current_Pauli.bin_vec[q_count];
            int z_bit = current_Pauli.bin_vec[q_count + n];
            if (x_bit == 1 && z_bit == 0)
                depth = -1;  // rm_layer = 1
            else
                depth = -2;  // rm_layer = 2
        } else {
            // Subsequent runs: initialize from previous state
            sv.initialize(state_vector);
            sv.reset(aux, rng);
            depth = -1;  // rm_layer = 1
        }

        // Hadamard test: H on ancilla
        sv.h(aux);

        // Controlled-Pauli on each magic qubit
        for (int i = q_count; i < n; ++i) {
            int j = i - q_count;  // Statevector qubit index
            int x_bit = current_Pauli.bin_vec[i];
            int z_bit = current_Pauli.bin_vec[i + n];

            if (x_bit == 0 && z_bit == 1) {
                // Controlled-Z: H·CX·H
                sv.h(j);
                sv.cx(aux, j);
                sv.h(j);
                depth += 3;
            } else if (x_bit == 1 && z_bit == 0) {
                // Controlled-X: CX
                sv.cx(aux, j);
                depth += 1;
            } else if (x_bit == 1 && z_bit == 1) {
                // Controlled-Y: S†·CX·S  (S³ = S†)
                sv.s(j); sv.s(j); sv.s(j);
                sv.cx(aux, j);
                sv.s(j);
                depth += 4;
            }
            // x=0, z=0 → identity, skip
        }

        // Close Hadamard test
        sv.h(aux);
        depth += 2;  // two H gates on ancilla

        // Measure ancilla
        int outcome = sv.measure(aux, rng);

        // Apply sign correction
        if (current_Pauli.bin_vec.back() == 1)
            outcome = (outcome + 1) % 2;

        // Save post-measurement state for next iteration
        state_vector = sv.amps;

        return {outcome, depth};

    } else {
        // t_count == 1: single magic qubit, no ancilla
        Statevector sv(1);
        prepare_magic_block(sv, blocks.at(0));

        int x_bit = current_Pauli.bin_vec[q_count];
        int z_bit = current_Pauli.bin_vec[2 * n - 1];  // bin_vec[-2] in Python

        int depth = 0;

        if (x_bit == 0 && z_bit == 1) {
            // Z basis: measure directly
            // depth from circuit = total_depth - 2 (subtracting H+T prep)
        } else if (x_bit == 1 && z_bit == 0) {
            // X basis: H then measure
            sv.h(0);
            depth = 1;
        } else if (x_bit == 1 && z_bit == 1) {
            // Y basis: H·S·H then measure
            sv.h(0);
            sv.s(0);
            sv.h(0);
            depth = 3;
        }

        int outcome = sv.measure(0, rng);

        if (current_Pauli.bin_vec.back() == 1)
            outcome = (outcome + 1) % 2;

        state_vector = sv.amps;

        return {outcome, depth};
    }
}

// ---------- [M5] qu_computing_lazy ----------
static const int LAZY_MAX_ACTIVE = 24;
// Hadamard test on the statevector of the ACTIVE magic blocks (+ one auxiliary
// qubit on top, measured and dropped each time).  Blocks are activated (tensored in,
// in their resource state) when the Pauli first acts on one of their qubits.
QuComputingResult qu_computing_lazy(int q_count, int t_count,
                                    const PauliOperator& current_Pauli,
                                    LazyMagicState& st,
                                    const std::vector<MagicBlock>& blocks,
                                    std::mt19937& rng) {
    const int n = q_count + t_count;
    if (static_cast<int>(st.pos.size()) != t_count) st.pos.assign(t_count, -1);
    if (st.amps.empty()) { st.amps.assign(1, {1.0, 0.0}); st.n_active = 0; }

    // Activate the blocks touched by this Pauli.
    for (int j = 0; j < t_count; ++j) {
        bool touched = current_Pauli.bin_vec[q_count + j] || current_Pauli.bin_vec[n + q_count + j];
        if (!touched || st.pos[j] >= 0) continue;
        const MagicBlock* blk = nullptr;
        for (const auto& b : blocks)
            if (j >= b.first && j < b.first + b.size) { blk = &b; break; }
        if (!blk) throw std::logic_error("qu_computing_lazy: magic qubit outside every block");
        if (st.n_active + blk->size > LAZY_MAX_ACTIVE)   // 2^25 amplitudes with aux ~ 0.5 GB
            throw std::runtime_error("statevector mode: more than " +
                                     std::to_string(LAZY_MAX_ACTIVE) +
                                     " active magic qubits in one shot (use --dummy)");
        Statevector bs(blk->size);
        MagicBlock local = *blk;
        local.first = 0;
        prepare_magic_block(bs, local);
        const size_t old_dim = st.amps.size();
        std::vector<Statevector::Complex> next(old_dim * bs.amps.size());
        for (size_t b = 0; b < bs.amps.size(); ++b)
            for (size_t i = 0; i < old_dim; ++i)
                next[i + b * old_dim] = st.amps[i] * bs.amps[b];
        st.amps = std::move(next);
        for (int u = 0; u < blk->size; ++u) st.pos[blk->first + u] = st.n_active + u;
        st.n_active += blk->size;
    }

    // Auxiliary qubit on top, in |0>.
    const int aux = st.n_active;
    std::vector<Statevector::Complex> full(st.amps.size() * 2, {0.0, 0.0});
    std::copy(st.amps.begin(), st.amps.end(), full.begin());
    Statevector sv(std::move(full));

    int depth = -1;
    sv.h(aux);
    for (int j = 0; j < t_count; ++j) {
        int x_bit = current_Pauli.bin_vec[q_count + j];
        int z_bit = current_Pauli.bin_vec[n + q_count + j];
        if (!x_bit && !z_bit) continue;
        int k = st.pos[j];
        if (!x_bit && z_bit) {          // controlled-Z = H CX H
            sv.h(k); sv.cx(aux, k); sv.h(k); depth += 3;
        } else if (x_bit && !z_bit) {   // controlled-X
            sv.cx(aux, k); depth += 1;
        } else {                        // controlled-Y = S^3 CX S
            sv.s(k); sv.s(k); sv.s(k); sv.cx(aux, k); sv.s(k); depth += 4;
        }
    }
    sv.h(aux);
    depth += 2;
    int raw = sv.measure(aux, rng);

    // Drop the (now classical) auxiliary qubit.
    const size_t half = st.amps.size();
    for (size_t i = 0; i < half; ++i) st.amps[i] = sv.amps[i + (raw ? half : 0)];

    int outcome = raw;
    if (current_Pauli.bin_vec.back() == 1) outcome ^= 1;
    return {outcome, depth};
}

// ---------- [#2] statevector modes ----------

SvMode parse_sv_mode(const std::string& s) {
    if (s == "auto") return SvMode::Auto;
    if (s == "eager") return SvMode::Eager;
    if (s == "lazy") return SvMode::Lazy;
    if (s == "compressed") return SvMode::Compressed;
    throw std::invalid_argument("--sv-mode must be auto, eager, lazy or compressed, not '" +
                                s + "'");
}

const char* sv_mode_name(SvMode m) {
    switch (m) {
        case SvMode::Auto: return "auto";
        case SvMode::Eager: return "eager";
        case SvMode::Lazy: return "lazy";
        case SvMode::Compressed: return "compressed";
    }
    return "?";
}

// Mode actually used: Auto -> Compressed (with or without rotations).
static SvMode resolve_sv_mode(SvMode m, bool /*rus_mode*/) {
    return m == SvMode::Auto ? SvMode::Compressed : m;
}

// ---------- [C5] LiveCount ----------
void LiveCount::on_quantum_measurement(int q_count, int t_count, const PauliOperator& P,
                                       const std::vector<MagicBlock>& blocks) {
    const int n = q_count + t_count;
    const auto& bv = P.bin_vec;
    if (block_of.empty()) {                    // magic qubit -> its first qubit, size
        block_of.resize(t_count);
        block_size.assign(t_count, 1);         // T-only path (no blocks yet): one each
        for (int j = 0; j < t_count; ++j) block_of[j] = j;
        active.assign(t_count, 0);
        synced_blocks = 0;
    }
    // [P2.1] Incrementally sync any newly added dynamic RUS blocks.
    for (size_t bi = synced_blocks; bi < blocks.size(); ++bi) {
        const auto& b = blocks[bi];
        if (b.first < t_count && block_size[b.first] != b.size) {
            for (int u = 0; u < b.size; ++u) {
                block_of.at(b.first + u) = b.first;
                block_size.at(b.first + u) = b.size;
            }
        }
    }
    synced_blocks = blocks.size();
    for (int j = 0; j < t_count; ++j) {
        if (!(bv[q_count + j] || bv[n + q_count + j])) continue;
        const int b = block_of[j];
        if (!active[b]) { active[b] = 1; activated += block_size[j]; }
    }
    peak = std::max(peak, activated - n_meas);
    ++n_meas;
}

void LiveCount::on_quantum_measurement_packed(int t_count, const uint64_t* mx, const uint64_t* mz,
                                              const std::vector<MagicBlock>& blocks) {
    if (block_of.empty()) {
        block_of.resize(t_count);
        block_size.assign(t_count, 1);
        for (int j = 0; j < t_count; ++j) block_of[j] = j;
        active.assign(t_count, 0);
        synced_blocks = 0;
    }
    for (size_t bi = synced_blocks; bi < blocks.size(); ++bi) {
        const auto& b = blocks[bi];
        if (b.first < t_count && block_size[b.first] != b.size) {
            for (int u = 0; u < b.size; ++u) {
                block_of.at(b.first + u) = b.first;
                block_size.at(b.first + u) = b.size;
            }
        }
    }
    synced_blocks = blocks.size();
    const int wm = (t_count + 63) / 64;
    for (int w = 0; w < wm; ++w) {
        uint64_t sup = mx[w] | mz[w];
        while (sup) {
            const int j = (w << 6) + __builtin_ctzll(sup);
            sup &= sup - 1;
            const int b = block_of[j];
            if (!active[b]) { active[b] = 1; activated += block_size[j]; }
        }
    }
    peak = std::max(peak, activated - n_meas);
    ++n_meas;
}

// ---------- [P5, 2026-12-03] dephased skeleton (report Proposition 5) ----------
// See SkeletonCounts in pbc_compiler.h.  Unsigned stabilizer generators of |0^q>, updated
// by the unconditional Clifford lines; a gadget CNOT q_stab[d] -> q_magic[j] keeps only
// the elements commuting with Z_d (Z-dephasing of d).  O(q^2) per line, q = data qubits.
SkeletonCounts dephased_skeleton_counts(const std::vector<std::string>& msi_lines,
                                        int q_count) {
    SkeletonCounts out;
    const int q = q_count;
    std::vector<std::vector<uint8_t>> gx, gz;           // generator k: X part, Z part
    for (int i = 0; i < q; ++i) {
        gx.emplace_back(q, 0);
        gz.emplace_back(q, 0);
        gz[i][i] = 1;
    }
    auto h = [&](int a) { for (size_t k = 0; k < gx.size(); ++k) std::swap(gx[k][a], gz[k][a]); };
    auto s = [&](int a) { for (size_t k = 0; k < gx.size(); ++k) gz[k][a] ^= gx[k][a]; };
    auto cx = [&](int a, int b) {
        for (size_t k = 0; k < gx.size(); ++k) { gx[k][b] ^= gx[k][a]; gz[k][a] ^= gz[k][b]; }
    };
    auto dephase = [&](int d) {
        int piv = -1;
        for (int k = 0; k < static_cast<int>(gx.size()); ++k)
            if (gx[k][d]) { piv = k; break; }
        if (piv < 0) return;
        for (int k = 0; k < static_cast<int>(gx.size()); ++k)
            if (k != piv && gx[k][d])
                for (int i = 0; i < q; ++i) { gx[k][i] ^= gx[piv][i]; gz[k][i] ^= gz[piv][i]; }
        gx.erase(gx.begin() + piv);
        gz.erase(gz.begin() + piv);
    };
    // (is_magic, index) of every q_stab[...] / q_magic[...] reference, in order
    auto refs = [](const std::string& l) {
        std::vector<std::pair<bool, int>> r;
        for (size_t p = 0; (p = l.find("q_", p)) != std::string::npos; ++p) {
            bool magic;
            if (l.compare(p, 7, "q_stab[") == 0) magic = false;
            else if (l.compare(p, 8, "q_magic[") == 0) magic = true;
            else continue;
            const size_t b = l.find('[', p), e = l.find(']', b);
            if (e == std::string::npos) return std::vector<std::pair<bool, int>>{{true, -1}};
            r.push_back({magic, std::stoi(l.substr(b + 1, e - b - 1))});
            p = e;
        }
        return r;
    };
    std::vector<char> measured(q, 0);
    // [review 2026-12-05, P1.4] A Clifford conditioned on an auxiliary outcome (merged class,
    // reduced CS/CCZ block [2b S3]) acts on the data qubits and is not modelled: no
    // prediction.  The test used to be "the circuit declares c_aux", which also switched the
    // check off for every --two-sided / --reorder run whose auxiliary measurements are early
    // readouts only.  Those need nothing new: an auxiliary qubit is a q_stab qubit that
    // starts in |0>, receives CNOTs and is measured, i.e. one more measured data qubit of the
    // skeleton below (its outcome is never read, and no later gate touches it).
    for (const auto& raw : msi_lines) {
        const size_t p0 = raw.find_first_not_of(" \t\r\n");
        if (p0 == std::string::npos || raw.compare(p0, 3, "if(") != 0) continue;
        const size_t close = raw.find(')', p0);
        if (raw.substr(p0, close == std::string::npos ? std::string::npos : close - p0).find("c_aux[") !=
            std::string::npos)
            return out;
    }
    for (const auto& raw : msi_lines) {
        const size_t p0 = raw.find_first_not_of(" \t\r\n");
        if (p0 == std::string::npos) continue;
        const std::string l = raw.substr(p0);
        if (starts_with(l, "if") || starts_with(l, "OPENQASM") || starts_with(l, "include") ||
            starts_with(l, "qreg") || starts_with(l, "creg") || starts_with(l, "barrier"))
            continue;                                   // conditional lines: see the header
        const auto r = refs(l);
        for (const auto& [mg, i] : r)
            if (i < 0 || (!mg && i >= q)) return out;   // malformed: no prediction
        bool any_magic = false;
        for (const auto& x : r) any_magic |= x.first;
        if (starts_with(l, "measure ")) {
            if (r.size() != 1) return out;
            if (!r[0].first) measured[r[0].second] = 1;
            continue;
        }
        if (starts_with(l, "cx ")) {
            if (r.size() != 2) return out;
            if (!r[0].first && r[1].first) { dephase(r[0].second); continue; }   // gadget
            if (!r[0].first && !r[1].first) { cx(r[0].second, r[1].second); continue; }
            return out;                                 // magic control: not modelled
        }
        if (any_magic) return out;
        if ((starts_with(l, "h ") || starts_with(l, "s ") || starts_with(l, "sdg ") ||
             starts_with(l, "x ") || starts_with(l, "y ") || starts_with(l, "z ")) && r.size() == 1) {
            if (l[0] == 'h') h(r[0].second);
            else if (l[0] == 's') s(r[0].second);       // S and S-dagger: same unsigned action
            continue;                                   // Paulis: no change
        }
        if (starts_with(l, "cz ") && r.size() == 2) {
            h(r[1].second); cx(r[0].second, r[1].second); h(r[1].second);
            continue;
        }
        return out;                                     // unknown operation: no prediction
    }
    for (int d = 0; d < q; ++d)
        if (measured[d]) { dephase(d); ++out.m; }
    // s: GF(2) rank of the generators restricted to the unmeasured qubits
    std::vector<std::vector<uint8_t>> rows;
    for (size_t k = 0; k < gx.size(); ++k) {
        std::vector<uint8_t> v;
        for (int i = 0; i < q; ++i)
            if (!measured[i]) { v.push_back(gx[k][i]); v.push_back(gz[k][i]); }
        rows.push_back(v);
    }
    int rank = 0;
    const int cols = rows.empty() ? 0 : static_cast<int>(rows[0].size());
    for (int c = 0; c < cols && rank < static_cast<int>(rows.size()); ++c) {
        int piv = -1;
        for (int k = rank; k < static_cast<int>(rows.size()); ++k)
            if (rows[k][c]) { piv = k; break; }
        if (piv < 0) continue;
        std::swap(rows[piv], rows[rank]);
        for (int k = 0; k < static_cast<int>(rows.size()); ++k)
            if (k != rank && rows[k][c])
                for (int j = 0; j < cols; ++j) rows[k][j] ^= rows[rank][j];
        ++rank;
    }
    out.valid = true;
    out.q = q;
    out.rank = static_cast<int>(gx.size());
    out.s = rank;
    out.A = q - out.rank;
    out.D = out.rank - out.s;
    out.offset = q - out.m - out.s;
    return out;
}

// ---------- [#2] qu_computing_compressed ----------
// Dense register cap: 2^26 amplitudes = 1 GB (peak ~1.5 GB while a qubit is added or
// removed).  By the rank bound the register needs at most q_count + 2 qubits.
static const int COMPRESSED_MAX_LIVE = 26;
static const int LIVE_BACKEND_MAX_LIVE = 63;

const char* pivot_policy_name(PivotPolicy p) {
    switch (p) {
        case PivotPolicy::Newest:    return "newest";
        case PivotPolicy::Oldest:    return "oldest";
        case PivotPolicy::Deadline:  return "deadline";
        case PivotPolicy::Weighted:  return "weighted";
        case PivotPolicy::Lookahead: return "lookahead";
        case PivotPolicy::HwAware:   return "hw-aware";
    }
    return "newest";
}

PivotPolicy parse_pivot_policy(const std::string& s) {
    if (s == "newest" || s == "lifo") return PivotPolicy::Newest;
    if (s == "oldest" || s == "fifo") return PivotPolicy::Oldest;
    if (s == "deadline") return PivotPolicy::Deadline;
    if (s == "weighted") return PivotPolicy::Weighted;
    if (s == "lookahead") return PivotPolicy::Lookahead;
    if (s == "hw-aware" || s == "hw") return PivotPolicy::HwAware;
    throw std::invalid_argument(
        "--pivot-policy must be newest, oldest, deadline, weighted, lookahead, or hw-aware");
}

PivotPolicy& pivot_policy_default() {
    static PivotPolicy p = PivotPolicy::Newest;
    return p;
}

const char* batch_readout_name(BatchReadoutMode m) {
    switch (m) {
        case BatchReadoutMode::Off:    return "off";
        case BatchReadoutMode::Strict: return "strict";
        case BatchReadoutMode::Dag:    return "dag";
    }
    return "off";
}

BatchReadoutMode parse_batch_readout(const std::string& s) {
    if (s == "off" || s == "none" || s == "0") return BatchReadoutMode::Off;
    if (s == "strict" || s == "inorder") return BatchReadoutMode::Strict;
    if (s == "dag" || s == "on" || s == "1") return BatchReadoutMode::Dag;
    throw std::invalid_argument("--batch-readout must be off, strict, or dag");
}

BatchReadoutMode& batch_readout_default() {
    static BatchReadoutMode m = BatchReadoutMode::Off;
    return m;
}

int& batch_width_cap_default() {
    static int w = 0;
    return w;
}

bool& sv_fp32_default() {
    static bool on = false;
    return on;
}

std::string& out_b8_path_default() {
    static std::string path;
    return path;
}

int& pivot_max_age_default() {
    static int k = 0;
    return k;
}

double& pivot_age_weight_default() {
    static double w = 1.0;
    return w;
}

int& pivot_horizon_default() {
    static int h = 2;
    return h;
}

ExecConfig ExecConfig::from_globals() {
    ExecConfig e;
    e.pivot_policy = pivot_policy_default();
    e.pivot_max_age = pivot_max_age_default();
    e.pivot_age_weight = pivot_age_weight_default();
    e.pivot_horizon = pivot_horizon_default();
    e.batch_readout = batch_readout_default();
    e.batch_width_cap = batch_width_cap_default();
    e.sv_fp32 = sv_fp32_default();
    e.out_b8_path = out_b8_path_default();
    return e;
}

static void compute_post_h_hs_gens(const CompressedMagicState& st,
                                   uint64_t x_mask, uint64_t y_mask,
                                   std::vector<uint64_t>& out_lx,
                                   std::vector<uint64_t>& out_lz) {
    const size_t ag = st.active_gens.size();
    out_lx.resize(ag);
    out_lz.resize(ag);
    const uint64_t inv_ym = ~y_mask;
    const uint64_t inv_xm = ~x_mask;
    for (size_t i = 0; i < ag; ++i) {
        const int g = st.active_gens[i];
        uint64_t lx = st.live_x[g];
        uint64_t lz = st.live_z[g];
        if (y_mask) {
            const uint64_t yx = lx & y_mask;
            const uint64_t yz = lz & y_mask;
            lx = (lx & inv_ym) | (yx ^ yz);
            lz = (lz & inv_ym) | yx;
        }
        if (x_mask) {
            const uint64_t hx = lx & x_mask;
            const uint64_t hz = lz & x_mask;
            lx = (lx & inv_xm) | hz;
            lz = (lz & inv_xm) | hx;
        }
        out_lx[i] = lx;
        out_lz[i] = lz;
    }
}

static double eval_pivot_frame_weight(int k,
                                      const std::vector<uint64_t>& post_lx,
                                      const std::vector<uint64_t>& post_lz,
                                      uint64_t live_sup,
                                      int horizon) {
    const uint64_t k_mask = uint64_t(1) << k;
    const uint64_t other_mask = live_sup & ~k_mask;
    const uint64_t inv_k = ~k_mask;
    double total_wt = 0.0;
    double active_cnt = 0.0;
    int deg[64] = {};
    const size_t ag = post_lx.size();
    for (size_t i = 0; i < ag; ++i) {
        uint64_t lx = post_lx[i];
        uint64_t lz = post_lz[i];
        if (other_mask && (lz & k_mask)) lz ^= other_mask;
        lx &= inv_k;
        lz &= inv_k;
        const uint64_t sup = lx | lz;
        if (sup) {
            total_wt += static_cast<double>(__builtin_popcountll(sup));
            active_cnt += 1.0;
            if (horizon >= 2) {
                uint64_t tmp = sup;
                while (tmp) {
                    const int b = __builtin_ctzll(tmp);
                    tmp &= tmp - 1;
                    ++deg[b];
                }
            }
        }
    }
    if (horizon <= 1) return total_wt;
    double pair_load = 0.0;
    for (int b = 0; b < 64; ++b) {
        if (deg[b] > 1) {
            const double d = static_cast<double>(deg[b]);
            pair_load += (horizon >= 3) ? (d * (d - 1.0) * 0.5) : d;
        }
    }
    return total_wt + 0.5 * active_cnt + (horizon >= 3 ? 0.05 : 0.15) * pair_load;
}

static int select_pivot_slot(const CompressedMagicState& st,
                             uint64_t live_sup,
                             uint64_t x_mask,
                             uint64_t y_mask) {
    if (st.pivot_policy == PivotPolicy::Newest)
        return 63 - __builtin_clzll(live_sup);
    if (st.pivot_policy == PivotPolicy::Oldest)
        return __builtin_ctzll(live_sup);
    if ((live_sup & (live_sup - 1ULL)) == 0)
        return __builtin_ctzll(live_sup);

    auto age_of = [&](int k) -> int {
        if (k >= 0 && k < static_cast<int>(st.slot_birth.size()))
            return st.n_meas - st.slot_birth[static_cast<size_t>(k)];
        return 1;
    };

    if (st.pivot_policy == PivotPolicy::Deadline) {
        const int max_age = st.pivot_max_age;
        if (max_age > 0) {
            int best_k = -1;
            int best_age = -1;
            uint64_t m = live_sup;
            while (m) {
                const int k = __builtin_ctzll(m);
                m &= m - 1ULL;
                const int a = age_of(k);
                if (a >= max_age && a > best_age) {
                    best_age = a;
                    best_k = k;
                }
            }
            if (best_k >= 0) return best_k;
        }
        return 63 - __builtin_clzll(live_sup);
    }

    if (st.pivot_policy == PivotPolicy::HwAware && st.backend != nullptr) {
        int ages[64] = {};
        const int lim = std::min(st.n_live, 64);
        for (int s = 0; s < lim; ++s) ages[s] = age_of(s);
        const int pk = st.backend->choose_pivot(live_sup, ages, st.n_live);
        if (pk >= 0 && pk < 64 && ((live_sup >> pk) & 1ULL)) return pk;
    }

    // Weighted, Lookahead, or HwAware fallback
    std::vector<uint64_t> post_lx, post_lz;
    compute_post_h_hs_gens(st, x_mask, y_mask, post_lx, post_lz);
    const int horizon = (st.pivot_policy == PivotPolicy::Lookahead)
        ? std::max(1, std::min(3, st.pivot_horizon))
        : 1;
    const double lambda = (st.pivot_policy == PivotPolicy::Weighted ||
                           st.pivot_policy == PivotPolicy::HwAware)
        ? st.pivot_age_weight
        : 0.0;

    int best_k = __builtin_ctzll(live_sup);
    double best_score = 1e300;
    uint64_t m = live_sup;
    while (m) {
        const int k = __builtin_ctzll(m);
        m &= m - 1ULL;
        const double w = eval_pivot_frame_weight(k, post_lx, post_lz, live_sup, horizon);
        const double score = w - lambda * static_cast<double>(age_of(k));
        if (score < best_score - 1e-12) {
            best_score = score;
            best_k = k;
        }
    }
    return best_k;
}

// Stack-allocated magic block resource amplitudes (zero heap allocation).
static inline size_t prepare_magic_block_small(const MagicBlock& blk,
                                               Statevector::Complex out[8]) {
    constexpr double S2 = 0.7071067811865475;
    constexpr double S8 = 0.3535533905932738;  // 1 / sqrt(8)
    switch (blk.kind) {
        case GadgetKind::T:
            out[0] = {S2, 0.0};
            out[1] = {0.5, 0.5};
            return 2;
        case GadgetKind::Tdg:
            out[0] = {S2, 0.0};
            out[1] = {0.5, -0.5};
            return 2;
        case GadgetKind::CS:
            out[0] = {0.5, 0.0};
            out[1] = {0.5, 0.0};
            out[2] = {0.5, 0.0};
            out[3] = {0.0, 0.5};
            return 4;
        case GadgetKind::CSdg:
            out[0] = {0.5, 0.0};
            out[1] = {0.5, 0.0};
            out[2] = {0.5, 0.0};
            out[3] = {0.0, -0.5};
            return 4;
        case GadgetKind::CCZ:
            for (int i = 0; i < 7; ++i) out[i] = {S8, 0.0};
            out[7] = {-S8, 0.0};
            return 8;
        case GadgetKind::Rot:
            out[0] = {S2, 0.0};
            out[1] = {S2 * std::cos(blk.angle), S2 * std::sin(blk.angle)};
            return 2;
    }
    throw std::logic_error("prepare_magic_block_small: unknown GadgetKind");
}

QuComputingResult qu_computing_compressed_packed(int /*q_count*/, int t_count,
                                                 const uint64_t* mx, const uint64_t* mz,
                                                 uint8_t sign,
                                                 CompressedMagicState& st,
                                                 const std::vector<MagicBlock>& blocks,
                                                 std::mt19937& rng) {
    const int wm = (t_count + 63) / 64;
    if (static_cast<int>(st.slot.size()) != t_count) {
        st.slot.assign(t_count, -1);
        st.block_of.assign(t_count, -1);
        st.synced_blocks = 0;
        st.rem_stride = std::max(1, wm);
        st.rem_val.assign(st.rem_stride, 0);
    }
    // [P2.1] Incrementally sync any newly added dynamic RUS blocks into st.block_of.
    for (size_t b = st.synced_blocks; b < blocks.size(); ++b) {
        for (int u = 0; u < blocks[b].size; ++u)
            st.block_of.at(blocks[b].first + u) = static_cast<int>(b);
    }
    st.synced_blocks = blocks.size();
    if (!st.backend && st.amps.empty()) { st.amps.assign(1, {1.0, 0.0}); st.n_live = 0; }

    // 1. Activate the blocks this Pauli touches: tensor factor in its resource state,
    //    new slots on the highest bits.  [C5, 2026-12-02] The cap is checked for all
    //    new blocks together, before anything is allocated (as in PBC_cpp_opt).
    int last_new_bi = -1;
    {
        int n_new = 0;
        st.counted.assign(blocks.size(), 0);
        for (int w = 0; w < wm; ++w) {
            uint64_t sup = mx[w] | mz[w];
            while (sup) {
                const int j = (w << 6) + __builtin_ctzll(sup);
                sup &= sup - 1;
                if (st.slot[j] >= 0) continue;
                const int bi = st.block_of[j];
                if (bi < 0)
                    throw std::logic_error("qu_computing_compressed: magic qubit outside every block");
                if (!st.counted[bi]) {
                    st.counted[bi] = 1;
                    n_new += blocks[bi].size;
                    last_new_bi = bi;
                }
            }
        }
        if (st.backend) {
            if (st.n_live + n_new > st.backend_limit || st.n_live + n_new > LIVE_BACKEND_MAX_LIVE)
                throw std::runtime_error("live backend: requested register exceeds configured capacity");
        } else if (st.n_live + n_new > COMPRESSED_MAX_LIVE) {
            throw std::runtime_error("statevector mode (compressed): more than " +
                                     std::to_string(COMPRESSED_MAX_LIVE) +
                                     " live magic qubits in one shot (use --dummy)");
        }
    }
    bool has_deferred = false;
    int deferred_live = -1;
    Statevector::Complex def_amps[8];
    const bool allow_defer = (!st.backend && st.pivot_policy == PivotPolicy::Newest &&
                              last_new_bi >= 0 && blocks[last_new_bi].size == 1);
    const bool track_age = (st.pivot_policy == PivotPolicy::Deadline ||
                            st.pivot_policy == PivotPolicy::Weighted ||
                            st.pivot_policy == PivotPolicy::HwAware);
    for (int w = 0; w < wm; ++w) {
        uint64_t sup = mx[w] | mz[w];
        while (sup) {
            const int j = (w << 6) + __builtin_ctzll(sup);
            sup &= sup - 1;
            if (st.slot[j] >= 0) continue;
            const int bi = st.block_of[j];
            if (bi < 0)
                throw std::logic_error("qu_computing_compressed: magic qubit outside every block");
            const MagicBlock& blk = blocks[bi];
            if (st.backend) {
                st.backend->prepare({blk.kind, st.n_live, blk.size, blk.angle});
            } else if (allow_defer && bi == last_new_bi) {
                prepare_magic_block_small(blk, def_amps);
                has_deferred = true;
                deferred_live = st.n_live;
            } else {
                Statevector::Complex blk_amps[8];
                const size_t bdim = prepare_magic_block_small(blk, blk_amps);
                const size_t old_dim = st.amps.size();
                st.scratch_amps.resize(old_dim * bdim);
                sv_tensor_magic_block(st.amps.data(), old_dim, blk_amps, bdim,
                                      st.scratch_amps.data(), st.sv_threads);
                st.amps.swap(st.scratch_amps);
            }
            const size_t old_rem_sz = st.rem_x.size();
            st.rem_x.resize(old_rem_sz + static_cast<size_t>(2 * blk.size) * st.rem_stride, 0);
            st.rem_z.resize(old_rem_sz + static_cast<size_t>(2 * blk.size) * st.rem_stride, 0);
            for (int u = 0; u < blk.size; ++u) {
                const int s = st.n_slots++;
                st.slot[blk.first + u] = s;
                st.pos.push_back(st.n_live + u);
                if (track_age) st.slot_birth.push_back(st.n_meas);
                const int g0 = 2 * s;
                const uint64_t bit_u = uint64_t(1) << (st.n_live + u);
                // g0 = U X_s U^dagger = X_{live+u}; g0+1 = U Z_s U^dagger = Z_{live+u}
                st.live_x.push_back(bit_u);
                st.live_z.push_back(0);
                st.gen_ph.push_back(0);
                st.gen_rem_words.push_back(0);
                st.active_gens.push_back(g0);

                st.live_x.push_back(0);
                st.live_z.push_back(bit_u);
                st.gen_ph.push_back(0);
                st.gen_rem_words.push_back(0);
                st.active_gens.push_back(g0 + 1);
            }
            st.n_live += blk.size;
        }
    }
    st.max_live = std::max(st.max_live, st.n_live);

    // 2. Evaluate U P U^dagger directly by multiplying the O(weight) frame generators
    //    for the magic qubits in supp(P).  In X-before-Z convention:
    //    (i^a X^x1 Z^z1)(i^b X^x2 Z^z2) = i^{a + b + 2*popc(z1 & x2)} X^{x1^x2} Z^{z1^z2}.
    const int rw = (st.n_removed + 63) >> 6;
    st.acc_rx.assign(rw, 0);
    st.acc_rz.assign(rw, 0);
    uint64_t* __restrict__ arx = st.acc_rx.data();
    uint64_t* __restrict__ arz = st.acc_rz.data();
    const int rstride = st.rem_stride;
    uint64_t acc_lx = 0, acc_lz = 0;
    int sp_phase = 0;

    auto mul_gen = [&](int g) {
        int dot = __builtin_popcountll(acc_lz & st.live_x[g]);
        acc_lx ^= st.live_x[g];
        acc_lz ^= st.live_z[g];
        const int grw = st.gen_rem_words[g];
        if (grw > 0) {
            const size_t base = static_cast<size_t>(g) * rstride;
            const uint64_t* __restrict__ gx = st.rem_x.data() + base;
            const uint64_t* __restrict__ gz = st.rem_z.data() + base;
            for (int w = 0; w < grw; ++w) {
                dot += __builtin_popcountll(arz[w] & gx[w]);
                arx[w] ^= gx[w];
                arz[w] ^= gz[w];
            }
        }
        sp_phase = (sp_phase + st.gen_ph[g] + 2 * dot) & 3;
    };

    for (int w = 0; w < wm; ++w) {
        uint64_t sup = mx[w] | mz[w];
        while (sup) {
            const int bit = __builtin_ctzll(sup);
            sup &= sup - 1;
            const int j = (w << 6) + bit;
            const uint64_t x = (mx[w] >> bit) & 1;
            const uint64_t z = (mz[w] >> bit) & 1;
            const int s = st.slot[j];
            if (x) mul_gen(2 * s);
            if (z) mul_gen(2 * s + 1);
            if (x & z) sp_phase = (sp_phase + 1) & 3;   // Y_s = i X_s Z_s
        }
    }

    // 3. Removed slots carry a known Z value; any remaining X there means anti-commutation.
    int val_par = 0;
    for (int w = 0; w < rw; ++w) {
        if (arx[w])
            throw std::logic_error("qu_computing_compressed: Pauli anti-commutes with an "
                                   "earlier quantum measurement");
        val_par += __builtin_popcountll(arz[w] & st.rem_val[w]);
    }
    sp_phase = (sp_phase + 2 * val_par) & 3;

    // 4. Reduce the live part to i^phase Z_pivot, update active frame generators in one
    //    bit-parallel pass, fuse CX + prob0 + shrink on the statevector, and remove pivot.
    const uint64_t live_sup = acc_lx | acc_lz;

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    // Eager's sv.reset of its auxiliary qubit draws one number before every quantum
    // measurement after the first (t > 1); reproduced so that the outcomes coincide.
    if (st.eager_rng && st.n_meas > 0 && t_count > 1) (void)dist(rng);
    ++st.n_meas;
    auto materialize_deferred = [&]() {
        if (!has_deferred) return;
        const size_t old_dim = st.amps.size();
        st.scratch_amps.resize(old_dim * 2);
        sv_tensor_magic_block(st.amps.data(), old_dim, def_amps, 2,
                              st.scratch_amps.data(), st.sv_threads);
        st.amps.swap(st.scratch_amps);
        has_deferred = false;
    };

    int raw;
    if (live_sup == 0) {
        materialize_deferred();
        // +-identity on the live register: the outcome is already fixed.
        if (sp_phase & 1)
            throw std::logic_error("qu_computing_compressed: non-Hermitian Pauli");
        const double p0 = (sp_phase == 0) ? 1.0 : 0.0;
        raw = (dist(rng) < p0) ? 0 : 1;            // same RNG use as the other modes
    } else {
        const uint64_t y_mask = acc_lx & acc_lz;
        const uint64_t x_mask = acc_lx & ~acc_lz;
        // Each Y qubit adds +1 to sp_phase under S then H (Y -> -X -> -Z).
        sp_phase = (sp_phase + __builtin_popcountll(y_mask)) & 3;
        if (sp_phase & 1)
            throw std::logic_error("qu_computing_compressed: non-Hermitian Pauli");

        // Choose pivot qubit in live_sup according to st.pivot_policy.
        const int k = select_pivot_slot(st, live_sup, x_mask, y_mask);
        const uint64_t k_mask = uint64_t(1) << k;
        const uint64_t other_mask = live_sup & ~k_mask;

        uint64_t bit;
        if (st.backend) {
            const int b = st.backend->measure_release(
                {st.n_live, k, x_mask, y_mask, other_mask, dist(rng), sp_phase == 2,
                 st.next_gates_feedback, st.next_causal_depth});
            if (b != 0 && b != 1)
                throw std::runtime_error("live backend: expected a binary measurement");
            bit = static_cast<uint64_t>(b);
            raw = b ^ (sp_phase == 2);
        } else if (has_deferred && k == deferred_live) {
            // Deferred top-qubit fusion: never allocate 2^W amplitudes when the
            // newly activated single-qubit magic block is immediately the pivot.
            constexpr double INV_S2 = 0.7071067811865475;
            Statevector::Complex ta0 = def_amps[0];
            Statevector::Complex ta1 = def_amps[1];
            if ((y_mask >> k) & 1ULL) {
                const Statevector::Complex b(-ta1.imag(), ta1.real());
                const Statevector::Complex n0 = (ta0 + b) * INV_S2;
                const Statevector::Complex n1 = (ta0 - b) * INV_S2;
                ta0 = n0; ta1 = n1;
            } else if ((x_mask >> k) & 1ULL) {
                const Statevector::Complex n0 = (ta0 + ta1) * INV_S2;
                const Statevector::Complex n1 = (ta0 - ta1) * INV_S2;
                ta0 = n0; ta1 = n1;
            }
            const uint64_t x_lo = x_mask & ~k_mask;
            const uint64_t y_lo = y_mask & ~k_mask;
            const size_t d_old = st.amps.size();
            const double na0 = std::norm(ta0);
            const double na1 = std::norm(ta1);

            double pk0;
            if (std::abs(na0 - na1) < 1e-15) {
                sv_apply_h_hs_masks(st.amps.data(), d_old, x_lo, y_lo, st.sv_threads);
                pk0 = 0.5;
            } else if (other_mask == 0) {
                sv_apply_h_hs_masks(st.amps.data(), d_old, x_lo, y_lo, st.sv_threads);
                pk0 = na0;
            } else if (((x_lo | y_lo) & ~uint64_t(1023)) == 0) {
                const double e0 = sv_apply_low_h_hs_and_parity0(
                    st.amps.data(), d_old, x_lo, y_lo, other_mask, st.sv_threads);
                pk0 = na0 * e0 + na1 * (1.0 - e0);
            } else {
                sv_apply_h_hs_masks(st.amps.data(), d_old, x_lo, y_lo, st.sv_threads);
                const double e0 = sv_parity0_prob(st.amps.data(), d_old, other_mask, st.sv_threads);
                pk0 = na0 * e0 + na1 * (1.0 - e0);
            }

            const double p0 = (sp_phase == 0) ? pk0 : 1.0 - pk0;
            raw = (dist(rng) < p0) ? 0 : 1;
            bit = static_cast<uint64_t>(raw ^ (sp_phase == 2 ? 1 : 0));
            const double prob = (raw == 0) ? p0 : 1.0 - p0;
            const double inv = 1.0 / std::sqrt(prob);

            const Statevector::Complex c0 = (bit == 0 ? ta0 : ta1) * inv;
            const Statevector::Complex c1 = (bit == 0 ? ta1 : ta0) * inv;
            sv_apply_parity_diag_inplace(st.amps.data(), d_old, other_mask, c0, c1, st.sv_threads);
            has_deferred = false;
        } else {
            materialize_deferred();
            const size_t d = st.amps.size();
            const size_t half = d >> 1;
            sv_apply_h_hs_masks(st.amps.data(), d, x_mask, y_mask, st.sv_threads);
            const double pk0 = sv_fused_prob0(st.amps.data(), d, k, other_mask, st.sv_threads);

            const double p0 = (sp_phase == 0) ? pk0 : 1.0 - pk0;   // P(Pauli = +1)
            raw = (dist(rng) < p0) ? 0 : 1;
            bit = static_cast<uint64_t>(raw ^ (sp_phase == 2 ? 1 : 0));
            const double prob = (raw == 0) ? p0 : 1.0 - p0;
            const double inv = 1.0 / std::sqrt(prob);

            st.scratch_amps.resize(half);
            sv_fused_shrink(st.amps.data(), d, k, other_mask, bit, inv,
                            st.scratch_amps.data(), st.sv_threads);
            st.amps.swap(st.scratch_amps);
        }

        // Update all active frame generators with (hs on y_mask, h on x_mask, cx on other_mask->k),
        // freeze bit k into removed slot rm, compact live bits > k down by 1, and retire dead gens.
        const int rm = st.n_removed;
        const int rm_w = rm >> 6;
        const uint64_t rm_bit = uint64_t(1) << (rm & 63);
        const uint64_t low_m = (uint64_t(1) << k) - 1ULL;
        const uint64_t inv_ym = ~y_mask;
        const uint64_t inv_xm = ~x_mask;
        uint64_t* __restrict__ lx_arr = st.live_x.data();
        uint64_t* __restrict__ lz_arr = st.live_z.data();
        uint8_t*  __restrict__ ph_arr = st.gen_ph.data();
        int*      __restrict__ grw_arr = st.gen_rem_words.data();

        size_t ai = 0;
        while (ai < st.active_gens.size()) {
            const int g = st.active_gens[ai];
            uint64_t lx = lx_arr[g];
            uint64_t lz = lz_arr[g];
            int ph = ph_arr[g];
            if (y_mask) {
                const uint64_t yx = lx & y_mask;
                const uint64_t yz = lz & y_mask;
                ph += __builtin_popcountll(yx) + 2 * __builtin_popcountll(yx & ~yz);
                lx = (lx & inv_ym) | (yx ^ yz);
                lz = (lz & inv_ym) | yx;
            }
            if (x_mask) {
                const uint64_t hx = lx & x_mask;
                const uint64_t hz = lz & x_mask;
                ph += 2 * __builtin_popcountll(hx & hz);
                lx = (lx & inv_xm) | hz;
                lz = (lz & inv_xm) | hx;
            }
            if (other_mask) {
                const uint64_t px_par = static_cast<uint64_t>(__builtin_parityll(lx & other_mask));
                lx ^= (px_par << k);
                if (lz & k_mask) lz ^= other_mask;
            }
            const uint64_t xk = (lx >> k) & 1ULL;
            const uint64_t zk = (lz >> k) & 1ULL;
            if (xk | zk) {
                const size_t base = static_cast<size_t>(g) * rstride + rm_w;
                if (xk) st.rem_x[base] |= rm_bit;
                if (zk) st.rem_z[base] |= rm_bit;
                if (rm_w + 1 > grw_arr[g]) grw_arr[g] = rm_w + 1;
            }
            lx = (lx & low_m) | ((lx >> 1) & ~low_m);
            lz = (lz & low_m) | ((lz >> 1) & ~low_m);
            lx_arr[g] = lx;
            lz_arr[g] = lz;
            ph_arr[g] = static_cast<uint8_t>(ph & 3);
            if ((lx | lz) == 0) {
                st.active_gens[ai] = st.active_gens.back();
                st.active_gens.pop_back();
                continue;
            }
            ++ai;
        }
        if (bit) st.rem_val[rm_w] |= rm_bit;
        if (track_age && k >= 0 && k < static_cast<int>(st.slot_birth.size())) {
            st.slot_birth.erase(st.slot_birth.begin() + k);
        }
        ++st.n_removed;
        --st.n_live;
    }

    int outcome = raw;
    if (sign == 1) outcome ^= 1;
    return {outcome, 0};
}

QuComputingResult qu_computing_compressed(int q_count, int t_count,
                                          const PauliOperator& current_Pauli,
                                          CompressedMagicState& st,
                                          const std::vector<MagicBlock>& blocks,
                                          std::mt19937& rng) {
    const int n = q_count + t_count;
    const int wm = (t_count + 63) / 64;
    std::vector<uint64_t> mx(wm, 0), mz(wm, 0);
    pack_magic_from_binvec(current_Pauli.bin_vec.data(), q_count, t_count, n,
                           mx.data(), mz.data(), wm);
    return qu_computing_compressed_packed(q_count, t_count, mx.data(), mz.data(),
                                          current_Pauli.bin_vec.back(), st, blocks, rng);
}

// [#2] One quantum measurement on the statevector in the requested representation.
static QuComputingResult measure_magic(SvMode mode, bool rus_mode, int q_count, int t_count,
                                       const PauliOperator& P,
                                       std::vector<Statevector::Complex>& eager_state,
                                       LazyMagicState& lazy, CompressedMagicState& comp,
                                       const std::vector<MagicBlock>& blocks,
                                       std::mt19937& rng) {
    switch (resolve_sv_mode(mode, rus_mode)) {
        case SvMode::Lazy:
            return qu_computing_lazy(q_count, t_count, P, lazy, blocks, rng);
        case SvMode::Compressed:
            comp.eager_rng = !rus_mode;      // RNG stream of the mode it replaces
            return qu_computing_compressed(q_count, t_count, P, comp, blocks, rng);
        default:
            return qu_computing_blocks(q_count, t_count, P, eager_state, blocks, rng);
    }
}

QuComputingResult qu_computing(int q_count, int t_count,
                               const PauliOperator& current_Pauli,
                               std::vector<Statevector::Complex>& state_vector,
                               const std::vector<int>& tdg_indices,
                               std::mt19937& rng) {
    return qu_computing_blocks(q_count, t_count, current_Pauli, state_vector,
                               blocks_from_tdg(t_count, tdg_indices), rng);
}

// ---------- compiling ----------

// [item 1] Index the if-lines of the shot's circuit_list by condition bit (once per
// shot, before the first resolution).  Requires every if-line to sit at or after
// first_gate_index, where compiling() inserts V lines; checked here.
static void build_if_index(PbcState& state) {
    state.if_by_bit.clear();
    state.if_pos.clear();
    state.if_done.clear();
    for (int i = 0; i < static_cast<int>(state.circuit_list.size()); ++i) {
        const auto& line = state.circuit_list[i];
        if (!starts_with(line, "if")) continue;
        if (i < state.first_gate_index)
            throw std::logic_error("build_if_index: if-line before the first gate: " + line);
        int id = static_cast<int>(state.if_pos.size());
        state.if_pos.push_back(i);
        state.if_done.push_back(0);
        for (const auto& key : parse_if_condition(line, nullptr)) {
            auto& ids = state.if_by_bit[key];
            if (ids.empty() || ids.back() != id) ids.push_back(id);
        }
    }
    state.if_index_built = true;
    state.if_v_base = state.v_inserted;
}

// [M5, item 1] Bit `bit` has just been recorded: resolve every if-line whose
// condition is now decided.  A line with a recorded 0 bit is dropped (a dropped
// conditional measurement writes 0 to its bit, as in OpenQASM, which is resolved
// in turn); a line whose bits are all recorded as 1 becomes unconditional
// ("rusfail" lines are counted and dropped); all other lines wait.  Only the lines
// that name a newly recorded bit are visited, in circuit order per bit.  This is
// equivalent to the former full scan after every measurement because an if-line
// only names bits written before it in the circuit; that is checked here
// (`writer_pos` = current position of the line that wrote `bit`; −1 skips it).
static void resolve_if_lines(PbcState& state, const std::string& bit, int writer_pos) {
    if (!state.if_index_built) build_if_index(state);
    const int shift = state.v_inserted - state.if_v_base;
    std::vector<std::pair<std::string, int>> pending{{bit, writer_pos}};
    while (!pending.empty()) {
        auto [b, wpos] = std::move(pending.back());
        pending.pop_back();
        auto found = state.if_by_bit.find(b);
        if (found == state.if_by_bit.end()) continue;
        for (int id : found->second) {
            if (state.if_done[id]) continue;
            const int pos = state.if_pos[id] + shift;
            if (pos < 0 || pos >= static_cast<int>(state.circuit_list.size()) ||
                !starts_with(state.circuit_list[pos], "if"))
                throw std::logic_error("resolve_if_lines: if-line index out of sync");
            auto& line = state.circuit_list[pos];
            if (pos <= wpos)
                throw std::logic_error("compiling: if-line names a bit measured after it: " + line);
            size_t gate_pos = 0;
            auto keys = parse_if_condition(line, &gate_pos);
            bool all_known = true, any_zero = false;
            for (const auto& key : keys) {
                auto it = state.cbit_values.find(key);
                if (it == state.cbit_values.end()) all_known = false;
                else if (it->second != 1) any_zero = true;
            }
            if (!any_zero && !all_known) continue;          // waits
            std::string gate = line.substr(gate_pos);
            state.if_done[id] = 1;
            if (any_zero) {
                if (starts_with(gate, "measure ")) {
                    auto arrow = gate.find("-> ");
                    auto semi = gate.find(';', arrow);
                    std::string target = gate.substr(arrow + 3, semi - arrow - 3);
                    state.cbit_values[target] = 0;
                    pending.emplace_back(std::move(target), pos);
                }
                line.clear();
            } else if (starts_with(gate, "rusfail")) {
                ++state.rus_failures;
                line.clear();
            } else {
                line = gate;
            }
        }
    }
}

// Shared body of the two compiling() overloads; mi == nullptr selects the
// unlabelled (inherited) rules, see pbc_compiler.h.
static void compiling_impl(PbcState& state, PauliOperator current_Pauli,
                           const MeasureInfo* mi) {
    const int v_before = state.v_inserted;                  // [item 1]
    int q_count = state.q_count;
    int t_count = state.t_count;

    // Phases of the PIPC Paulis (needed for dependent-case outcome).
    std::vector<int> Pauli_phases;
    Pauli_phases.reserve(state.pipc_Paulis.size());
    for (const auto& P : state.pipc_Paulis)
        Pauli_phases.push_back(P.bin_vec.back());

    int outcome = 0;

    int index_ac = current_Pauli.is_commuting(q_count, t_count,
                                              state.pipc_Paulis,
                                              &state.reduced_pipc_cache);

    if (index_ac != -1) {
        // Anti-commutes with pipc_Paulis[index_ac].
        // Post-select gadget measurements to 0; otherwise coin-flip.
        // [item 1] Labelled: the measured register decides.  Unlabelled (Task 2):
        // the first q_count + t_count processed outcomes count as gadgets.
        int total_processed = static_cast<int>(state.all_outcomes.size());
        bool gadget = mi ? mi->magic : (total_processed < q_count + t_count);
        if (gadget) {
            outcome = 0;
        } else {
            std::uniform_int_distribution<int> coin(0, 1);
            outcome = coin(state.rng);
        }

        const PauliOperator& P = state.pipc_Paulis[index_ac];
        int sP = state.pipc_outcomes[index_ac];
        const PauliOperator& Q = current_Pauli;
        int sQ = outcome;

        // Build the V gate string for the circuit list.
        std::string strP, strQ;
        for (auto b : P.bin_vec) strP += std::to_string(b);
        for (auto b : Q.bin_vec) strQ += std::to_string(b);
        std::string v_line = "v " + std::to_string(sP) + " " +
                             std::to_string(sQ) + " " + strP + " " + strQ + ";\n";
        state.circuit_list.insert(
            state.circuit_list.begin() + state.first_gate_index, v_line);
        ++state.v_inserted;                                  // [item 1] if-line index
        ++state.n_ac_steps;                                  // [P5]

    } else {
        // Commutes with all PIPC Paulis. Check independence.
        // Only back up the matrix when greedy is enabled (the only case
        // that needs to undo and redo is_independent).
        BitMatrix matrix_backup;
        if (state.greedy_order >= 0)
            matrix_backup = state.matrix;

        auto result = current_Pauli.is_independent(
            q_count, t_count, state.pipc_Paulis, state.matrix);

        if (result.tag != PauliOperator::IndependenceResult::INDEPENDENT)
            ++state.n_dd_steps;                              // [P5]
        if (result.tag == PauliOperator::IndependenceResult::DEPENDENT) {
            // Dependent: outcome determined from kernel.
            // We must compute the *actual* Pauli product of the contributing
            // pipc Paulis to get the correct multiplication phase.  The naive
            // XOR of individual sign bits misses the phase from the Pauli
            // group multiplication table (e.g. XX * YY = -ZZ, not +ZZ).
            int nc = current_Pauli.nr_columns();
            PauliOperator product_P(std::vector<uint8_t>(nc, 0));
            outcome = 0;
            int nr_rows = static_cast<int>(result.kernel.size());
            for (int i = 0; i < nr_rows - 1; ++i) {
                if (result.kernel[i] == 1) {
                    outcome = (outcome + state.pipc_outcomes[i + q_count]) % 2;
                    product_P.bin_vec = pauli_mult(q_count, product_P,
                                                   state.pipc_Paulis[i + q_count]);
                }
            }
            // product_P.bin_vec.back() is the sign of the product of
            // contributing signed Paulis (includes multiplication phase).
            outcome = (outcome + product_P.bin_vec.back() +
                       current_Pauli.bin_vec.back()) % 2;

        } else if (result.tag == PauliOperator::IndependenceResult::DETERMINISTIC) {
            outcome = result.outcome;

        } else {
            // Independent: needs quantum measurement.
            if (state.greedy_order >= 0) {
                current_Pauli = greedy(q_count, t_count,
                                       state.pipc_Paulis,
                                       state.pipc_outcomes,
                                       current_Pauli,
                                       state.greedy_order);
                // Re-do is_independent with the optimized Pauli on the old matrix.
                current_Pauli.is_independent(
                    q_count, t_count, state.pipc_Paulis, matrix_backup);
                state.matrix = std::move(matrix_backup);
            }

            // Quantum measurement: real simulation or dummy coin-flip.
            state.live.on_quantum_measurement(q_count, t_count, current_Pauli,   // [C5]
                                               state.magic_blocks);
            if (state.dummy) {
                outcome = qu_computing_dummy(current_Pauli, state.rng);
            } else {
                if (!state.first_qm)
                    state.state_vector.clear();
                if (state.magic_blocks.empty())
                    state.magic_blocks = blocks_from_tdg(t_count, state.tdg_indices);
                auto qr = measure_magic(state.sv_mode, state.rus_mode, q_count, t_count,
                                        current_Pauli, state.state_vector, state.lazy,
                                        state.comp, state.magic_blocks, state.rng);   // [#2]
                outcome = qr.outcome;
            }

            state.first_qm = true;
            state.pipc_Paulis.push_back(current_Pauli);
            state.pipc_outcomes.push_back(outcome);
            state.reduced_pipc_cache.push_back(
                reduce_pauli(current_Pauli, q_count, t_count));
        }
    }

    state.all_Paulis.push_back(current_Pauli);
    state.all_outcomes.push_back(outcome);

    if (mi) {                                               // [M5, item 1] labelled
        if (mi->magic) ++state.n_gadget_meas;
        if (mi->output)
            state.output_idx.push_back(static_cast<int>(state.all_outcomes.size()) - 1);
        if (!mi->cbit.empty()) {
            state.cbit_values[mi->cbit] = outcome;
            // the measure line moved by the V lines inserted above it in this call
            int writer_pos = mi->line < 0 ? -1 : mi->line + (state.v_inserted - v_before);
            resolve_if_lines(state, mi->cbit, writer_pos);
        }
        return;
    }

    // Unlabelled rules (Task 2 and single-step unit tests).
    // Process all consecutive conditional "if" lines following the measurement.
    // (T-gadgets have 1 if-line; T†-gadgets have 3 if-lines for S† = S·S·S.)
    // [magic fork] Conditions may involve several classical bits
    // ("if(c_magic[0]==1&&c_magic[1]==1) ...").  The one bit not yet recorded is
    // the bit written by this measurement and takes `outcome`; earlier bits are
    // looked up in state.cbit_values.  A gate is kept iff all its bits are 1.
    bool found_first_if = false;
    std::string new_key;
    for (int i = 0; i < static_cast<int>(state.circuit_list.size()); ++i) {
        auto& line = state.circuit_list[i];
        if (starts_with(line, "if")) {
            found_first_if = true;
            size_t gate_pos = 0;
            auto keys = parse_if_condition(line, &gate_pos);
            bool apply = true;
            for (const auto& key : keys) {
                auto it = state.cbit_values.find(key);
                int v;
                if (it == state.cbit_values.end()) {
                    if (!new_key.empty() && new_key != key)
                        throw std::logic_error(
                            "compiling: if-block depends on two unmeasured bits: " + line);
                    new_key = key;
                    state.cbit_values.emplace(key, outcome);
                    v = outcome;
                } else {
                    v = it->second;
                }
                if (v != 1) apply = false;
            }
            line = apply ? line.substr(gate_pos) : std::string();
        } else if (found_first_if) {
            // No more consecutive if-lines; done.
            break;
        }
    }
}

void compiling(PbcState& state, PauliOperator current_Pauli, const MeasureInfo& mi) {
    compiling_impl(state, std::move(current_Pauli), &mi);
}

void compiling(PbcState& state, PauliOperator current_Pauli) {
    compiling_impl(state, std::move(current_Pauli), nullptr);
}

// ---------- compiling_targeted ----------

void compiling_targeted(PbcState& state, PauliOperator current_Pauli,
                        const std::vector<std::string>& if_lines,
                        bool is_gadget) {
    int q_count = state.q_count;
    int t_count = state.t_count;

    int outcome = 0;

    int index_ac = current_Pauli.is_commuting(q_count, t_count,
                                              state.pipc_Paulis,
                                              &state.reduced_pipc_cache);

    if (index_ac != -1) {
        // Anti-commutes with pipc_Paulis[index_ac].
        // In standard PBC (circuit order), the first t_count measurements
        // are GMs and get post-selected to 0; the remaining q_count CMs
        // get coin-flipped.  With reordered measurements, we use the
        // is_gadget flag directly: GMs are post-selected, CMs are coin-flipped.
        if (is_gadget) {
            outcome = 0;
        } else {
            std::uniform_int_distribution<int> coin(0, 1);
            outcome = coin(state.rng);
        }

        const PauliOperator& P = state.pipc_Paulis[index_ac];
        int sP = state.pipc_outcomes[index_ac];
        const PauliOperator& Q = current_Pauli;
        int sQ = outcome;

        // Build the V gate string for the circuit list.
        std::string strP, strQ;
        for (auto b : P.bin_vec) strP += std::to_string(b);
        for (auto b : Q.bin_vec) strQ += std::to_string(b);
        std::string v_line = "v " + std::to_string(sP) + " " +
                             std::to_string(sQ) + " " + strP + " " + strQ + ";\n";
        state.circuit_list.insert(
            state.circuit_list.begin() + state.first_gate_index, v_line);
        ++state.v_inserted;                                  // [item 1] if-line index
        ++state.n_ac_steps;                                  // [P5]

    } else {
        // Commutes with all PIPC Paulis. Check independence.
        BitMatrix matrix_backup;
        if (state.greedy_order >= 0)
            matrix_backup = state.matrix;

        auto result = current_Pauli.is_independent(
            q_count, t_count, state.pipc_Paulis, state.matrix);

        if (result.tag != PauliOperator::IndependenceResult::INDEPENDENT)
            ++state.n_dd_steps;                              // [P5]
        if (result.tag == PauliOperator::IndependenceResult::DEPENDENT) {
            int nc = current_Pauli.nr_columns();
            PauliOperator product_P(std::vector<uint8_t>(nc, 0));
            outcome = 0;
            int nr_rows = static_cast<int>(result.kernel.size());
            for (int i = 0; i < nr_rows - 1; ++i) {
                if (result.kernel[i] == 1) {
                    outcome = (outcome + state.pipc_outcomes[i + q_count]) % 2;
                    product_P.bin_vec = pauli_mult(q_count, product_P,
                                                   state.pipc_Paulis[i + q_count]);
                }
            }
            outcome = (outcome + product_P.bin_vec.back() +
                       current_Pauli.bin_vec.back()) % 2;

        } else if (result.tag == PauliOperator::IndependenceResult::DETERMINISTIC) {
            outcome = result.outcome;

        } else {
            // Independent: needs quantum measurement.
            if (state.greedy_order >= 0) {
                current_Pauli = greedy(q_count, t_count,
                                       state.pipc_Paulis,
                                       state.pipc_outcomes,
                                       current_Pauli,
                                       state.greedy_order);
                current_Pauli.is_independent(
                    q_count, t_count, state.pipc_Paulis, matrix_backup);
                state.matrix = std::move(matrix_backup);
            }

            state.live.on_quantum_measurement(q_count, t_count, current_Pauli,   // [C5]
                                               state.magic_blocks);
            if (state.dummy) {
                outcome = qu_computing_dummy(current_Pauli, state.rng);
            } else {
                if (!state.first_qm)
                    state.state_vector.clear();
                if (state.magic_blocks.empty())                  // [#2] T-only path
                    state.magic_blocks = blocks_from_tdg(t_count, state.tdg_indices);
                auto qr = measure_magic(state.sv_mode, state.rus_mode, q_count, t_count,
                                        current_Pauli, state.state_vector, state.lazy,
                                        state.comp, state.magic_blocks, state.rng);
                outcome = qr.outcome;
            }

            state.first_qm = true;
            state.pipc_Paulis.push_back(current_Pauli);
            state.pipc_outcomes.push_back(outcome);
            state.reduced_pipc_cache.push_back(
                reduce_pauli(current_Pauli, q_count, t_count));
        }
    }

    state.all_Paulis.push_back(current_Pauli);
    state.all_outcomes.push_back(outcome);

    // Process the specific if-lines provided (from MeasurementOrder).
    // For GMs: 1 if-line (T) or 3 if-lines (T†). For CMs: empty list.
    for (const auto& if_line_str : if_lines) {
        // Find this if-line in the circuit list by string match.
        for (int i = 0; i < static_cast<int>(state.circuit_list.size()); ++i) {
            if (state.circuit_list[i] == if_line_str) {
                if (outcome == 0) {
                    state.circuit_list[i] = "";
                } else {
                    // Strip "if(c_magic[k]==1) " prefix → keep the gate.
                    auto sp = state.circuit_list[i].find(") ");
                    if (sp != std::string::npos)
                        state.circuit_list[i] =
                            state.circuit_list[i].substr(sp + 2);
                }
                break;  // each if-line appears once
            }
        }
    }
}

// ---------- ShotResult (shared by run_one_shot, run_one_shot_mbqc) ----------

// Per-shot result collected by each thread (avoids shared mutable state).
struct ShotResult {
    std::string outcome_str;
    double compiled_depth;
    double compiled_hs;
    double compiled_cx;
    double num_measured;
    double sum_magic_weight;  // sum of magic weights of actually measured Paulis
    // Detailed path info (empty unless shot < paths_to_file).
    std::string path_info;
    int max_magic_weight;     // [magic fork, M4] largest magic weight in this shot
    int gadget_meas;          // [M5] gadget measurements performed (every run since item 1)
    int rus_failures;         // [M5] capped ladders that ran out of rungs
    int sv_max_live;          // [#2] largest compressed register in this shot (else 0)
    int live_peak;            // [C5] LiveCount::peak of this shot (every mode)
    // [P5] classification counts of this shot: anti-commuting, dependent+deterministic,
    // quantum (independent) steps, and all processed measurements
    int n_ac = 0, n_dd = 0, n_q = 0, n_proc = 0;
};

// ---------- compiling_mbqc ----------

void compiling_mbqc(PbcStateMbqc& state, const MbqcMeasurement& meas) {
    const int q_count = state.q_count;
    const int t_count = state.t_count;
    const int n = q_count + t_count;
    const int row_idx = n + meas.qubit_idx;
    const int wm = (t_count + 63) / 64;

    // [P3.1, 2026-12-05] Keep packed 64-bit magic-Pauli cache synced with pipc_Paulis.
    int n_pipc_magic = 0;
    if (state.lazy_pipc) {
        state.packed_wm = wm;
        state.packed_full_w = state.tab.n_words();
        n_pipc_magic = static_cast<int>(state.packed_pipc_sign.size());
    } else {
        n_pipc_magic = static_cast<int>(state.pipc_Paulis.size()) - q_count;
        if (state.packed_wm != wm || static_cast<int>(state.packed_pipc_sign.size()) != n_pipc_magic) {
            sync_packed_pipc(state);
        }
    }
    if (static_cast<int>(state.scratch_mx.size()) < wm) {
        state.scratch_mx.resize(wm);
        state.scratch_mz.resize(wm);
    }

    int outcome = 0;

    // [Session 2] Ensure structural causal feedback-depth arrays are sized.
    if (static_cast<int>(state.q_fb_depth.size()) < n) state.q_fb_depth.resize(n, 0);
    if (static_cast<int>(state.pipc_fb_depth.size()) < q_count) state.pipc_fb_depth.resize(q_count, 0);
    int d_in = state.q_fb_depth[meas.qubit_idx];
    for (int b : meas.cond) {
        if (b >= 0 && b < static_cast<int>(state.cbit_fb_depth.size()))
            d_in = std::max(d_in, state.cbit_fb_depth[b]);
    }
    int m_depth = meas.gates_feedback ? d_in : 0;

    // 1. Fast sparse packed commutation check against Z_0..Z_{q-1} and packed pipc_Paulis[q..].
    int index_ac = state.tab.first_stab_x_bit(row_idx, q_count);
    uint8_t cur_sign = 0;
    bool trivial = false;
    if (index_ac == -1) {
        state.tab.extract_magic_packed(row_idx, q_count, t_count,
                                       state.scratch_mx.data(), state.scratch_mz.data(), cur_sign);
        const uint64_t* mx = state.scratch_mx.data();
        const uint64_t* mz = state.scratch_mz.data();
        // Collect only non-zero magic words (typically 1-2 words even when t=500, wm=8).
        int nz_idx[8];
        int nnz = 0;
        for (int w = 0; w < wm; ++w) {
            if (mx[w] | mz[w]) {
                if (nnz < 8) nz_idx[nnz] = w;
                ++nnz;
            }
        }
        if (nnz == 0) {
            trivial = true;
        } else if (n_pipc_magic > 0) {
            const uint64_t* px_base = state.packed_pipc_x.data();
            const uint64_t* pz_base = state.packed_pipc_z.data();
            if (nnz == 1) {
                const int w0 = nz_idx[0];
                const uint64_t x0 = mx[w0], z0 = mz[w0];
                const uint64_t* pxp = px_base + w0;
                const uint64_t* pzp = pz_base + w0;
                for (int k = 0; k < n_pipc_magic; ++k, pxp += wm, pzp += wm) {
                    if (__builtin_popcountll((x0 & *pzp) ^ (z0 & *pxp)) & 1) {
                        index_ac = q_count + k;
                        break;
                    }
                }
            } else if (nnz == 2) {
                const int w0 = nz_idx[0], w1 = nz_idx[1];
                const uint64_t x0 = mx[w0], z0 = mz[w0], x1 = mx[w1], z1 = mz[w1];
                for (int k = 0; k < n_pipc_magic; ++k) {
                    const size_t base = static_cast<size_t>(k) * wm;
                    const uint64_t acc = ((x0 & pz_base[base + w0]) ^ (z0 & px_base[base + w0])) ^
                                         ((x1 & pz_base[base + w1]) ^ (z1 & px_base[base + w1]));
                    if (__builtin_popcountll(acc) & 1) {
                        index_ac = q_count + k;
                        break;
                    }
                }
            } else if (nnz <= 8) {
                for (int k = 0; k < n_pipc_magic; ++k) {
                    const size_t base = static_cast<size_t>(k) * wm;
                    uint64_t acc = 0;
                    for (int i = 0; i < nnz; ++i) {
                        const int w = nz_idx[i];
                        acc ^= (mx[w] & pz_base[base + w]) ^ (mz[w] & px_base[base + w]);
                    }
                    if (__builtin_popcountll(acc) & 1) {
                        index_ac = q_count + k;
                        break;
                    }
                }
            } else {
                for (int k = 0; k < n_pipc_magic; ++k) {
                    const uint64_t* px = px_base + static_cast<size_t>(k) * wm;
                    const uint64_t* pz = pz_base + static_cast<size_t>(k) * wm;
                    uint64_t acc = 0;
                    for (int w = 0; w < wm; ++w) acc ^= (mx[w] & pz[w]) ^ (mz[w] & px[w]);
                    if (__builtin_popcountll(acc) & 1) {
                        index_ac = q_count + k;
                        break;
                    }
                }
            }
        }
    }

    if (index_ac != -1) {
        // Anti-commutes with pipc_Paulis[index_ac].
        if (state.record_all_paulis) {
            state.all_Paulis.push_back(state.tab.extract_z_pauli(meas.qubit_idx));
        }

        int total_processed = static_cast<int>(state.all_outcomes.size());
        bool gadget = state.count_rule ? (total_processed < q_count + t_count)
                                       : (meas.qubit_idx >= q_count);
        if (gadget) {
            outcome = 0;
        } else {
            std::uniform_int_distribution<int> coin(0, 1);
            outcome = coin(state.rng);
        }

        const int sP = state.pipc_outcomes[index_ac];
        const int sQ = outcome;
        if (sP != 0 || sQ != 0) {
            const int d_ac = (index_ac < static_cast<int>(state.pipc_fb_depth.size()))
                ? state.pipc_fb_depth[index_ac] : 0;
            d_in = std::max(d_in, d_ac);
            state.q_fb_depth[meas.qubit_idx] = std::max(state.q_fb_depth[meas.qubit_idx], d_ac);
            m_depth = meas.gates_feedback ? d_in : 0;
        }

        // Apply V-gate correction directly in packed words using row_idx as Q!
        if (index_ac < q_count) {
            state.tab.backward_v_with_row(index_ac, nullptr, row_idx, sP, sQ);
        } else if (state.lazy_pipc) {
            const int k = index_ac - q_count;
            const int fw = state.packed_full_w;
            state.tab.backward_v_with_packed_row(
                &state.packed_pipc_full_x[static_cast<size_t>(k) * fw],
                &state.packed_pipc_full_z[static_cast<size_t>(k) * fw],
                state.packed_pipc_sign[k], row_idx, sP, sQ);
        } else {
            state.tab.backward_v_with_row(-1, &state.pipc_Paulis[index_ac], row_idx, sP, sQ);
        }

        if (state.ac_stats) state.ac_stats->record(AcStats::Cls::AntiCommute, meas.num_if_lines > 0);
        ++state.n_ac_steps;                                  // [P5]

    } else {
        // Commutes with all PIPC Paulis.  (`trivial` already computed above.)
        if (trivial) {
            outcome = static_cast<int>(cur_sign);
            if (state.record_all_paulis) {
                state.all_Paulis.push_back(state.tab.extract_z_pauli(meas.qubit_idx));
            }
            if (state.ac_stats) state.ac_stats->record(AcStats::Cls::Deterministic, meas.num_if_lines > 0);
            ++state.n_dd_steps;                              // [P5]
        } else {
            // Check independence directly in BitMatrix using packed magic words!
            BitMatrix matrix_backup;
            if (state.greedy_order >= 0) matrix_backup = state.matrix;

            const int total_cols = 3 * t_count + 2;
            const int sel_cols = 2 * t_count;
            bool dependent = false;
            if (n_pipc_magic == 0) {
                if (state.matrix.total_cols_ != total_cols) state.matrix.reset(total_cols);
                const int r = state.matrix.push_row();
                state.matrix.set_magic_packed(r, state.scratch_mx.data(), state.scratch_mz.data(),
                                              t_count, cur_sign);
                state.matrix.set(r, sel_cols + 1, 1);
            } else {
                const int position = state.matrix.num_rows();
                const int r = state.matrix.push_row();
                state.matrix.set_magic_packed(r, state.scratch_mx.data(), state.scratch_mz.data(),
                                              t_count, cur_sign);
                state.matrix.set(r, sel_cols + 1 + position, 1);
                dependent = nullspace_into(state.matrix, state.kernel_scratch);
            }

            if (dependent) {
                // Dependent: compute product sign directly in packed magic words!
                state.prod_x.assign(wm, 0);
                state.prod_z.assign(wm, 0);
                uint64_t* px_acc = state.prod_x.data();
                uint64_t* pz_acc = state.prod_z.data();
                uint8_t prod_s = 0;
                outcome = 0;
                int d_dep = d_in;
                for (int i : state.kernel_scratch) {
                    outcome = (outcome + state.pipc_outcomes[i + q_count]) & 1;
                    if (i + q_count < static_cast<int>(state.pipc_fb_depth.size()))
                        d_dep = std::max(d_dep, state.pipc_fb_depth[i + q_count]);
                    const uint64_t* px = &state.packed_pipc_x[static_cast<size_t>(i) * wm];
                    const uint64_t* pz = &state.packed_pipc_z[static_cast<size_t>(i) * wm];
                    int gs = packed_g_sum(px_acc, pz_acc, px, pz, wm);
                    gs = ((gs + 2 * prod_s + 2 * state.packed_pipc_sign[i]) % 4 + 4) % 4;
                    for (int w = 0; w < wm; ++w) {
                        px_acc[w] ^= px[w];
                        pz_acc[w] ^= pz[w];
                    }
                    prod_s = (gs == 2) ? 1 : 0;
                }
                outcome = (outcome + prod_s + cur_sign) & 1;
                m_depth = meas.gates_feedback ? d_dep : 0;
                if (state.record_all_paulis) {
                    state.all_Paulis.push_back(state.tab.extract_z_pauli(meas.qubit_idx));
                }
                if (state.ac_stats) state.ac_stats->record(AcStats::Cls::Dependent, meas.num_if_lines > 0);
                ++state.n_dd_steps;                          // [P5]
            } else if (state.lazy_pipc) {
                // Independent (fast packed path: zero PauliOperator byte-vector allocations).
                state.live.on_quantum_measurement_packed(t_count, state.scratch_mx.data(),
                                                         state.scratch_mz.data(),
                                                         state.magic_blocks);
                if (state.dummy) {
                    std::uniform_int_distribution<int> coin(0, 1);
                    outcome = coin(state.rng);
                } else {
                    if (!state.first_qm)
                        state.state_vector.clear();
                    if (state.magic_blocks.empty())
                        state.magic_blocks = blocks_from_tdg(t_count, state.tdg_indices);
                    state.comp.eager_rng = !state.rus_mode;
                    state.comp.next_gates_feedback = meas.gates_feedback;
                    const int q_depth = meas.gates_feedback ? (d_in + 1) : 0;
                    state.comp.next_causal_depth = q_depth;
                    outcome = qu_computing_compressed_packed(
                        q_count, t_count, state.scratch_mx.data(), state.scratch_mz.data(),
                        cur_sign, state.comp, state.magic_blocks, state.rng).outcome;
                }
                m_depth = meas.gates_feedback ? (d_in + 1) : 0;
                state.first_qm = true;
                state.pipc_outcomes.push_back(outcome);
                state.pipc_fb_depth.push_back(m_depth);
                const int fw = state.packed_full_w;
                const size_t old_sz = state.packed_pipc_full_x.size();
                state.packed_pipc_full_x.resize(old_sz + static_cast<size_t>(fw));
                state.packed_pipc_full_z.resize(old_sz + static_cast<size_t>(fw));
                uint8_t row_sg = 0;
                state.tab.extract_row_packed(row_idx, &state.packed_pipc_full_x[old_sz],
                                             &state.packed_pipc_full_z[old_sz], row_sg);
                state.packed_pipc_x.insert(state.packed_pipc_x.end(),
                                           state.scratch_mx.begin(), state.scratch_mx.begin() + wm);
                state.packed_pipc_z.insert(state.packed_pipc_z.end(),
                                           state.scratch_mz.begin(), state.scratch_mz.begin() + wm);
                state.packed_pipc_sign.push_back(cur_sign);

                if (state.ac_stats) state.ac_stats->record(AcStats::Cls::Independent, meas.num_if_lines > 0);
            } else {
                // Independent: needs quantum measurement (full PauliOperator path).
                PauliOperator current_Pauli = state.tab.extract_z_pauli(meas.qubit_idx);
                if (state.greedy_order >= 0) {
                    current_Pauli = greedy(q_count, t_count,
                                           state.pipc_Paulis,
                                           state.pipc_outcomes,
                                           current_Pauli,
                                           state.greedy_order);
                    pack_magic_from_binvec(current_Pauli.bin_vec.data(), q_count, t_count, n,
                                           state.scratch_mx.data(), state.scratch_mz.data(), wm);
                    cur_sign = current_Pauli.bin_vec.back();
                    // Re-insert post-greedy Pauli into matrix_backup.
                    if (n_pipc_magic == 0) {
                        if (matrix_backup.total_cols_ != total_cols) matrix_backup.reset(total_cols);
                        const int r = matrix_backup.push_row();
                        matrix_backup.set_magic_packed(r, state.scratch_mx.data(),
                                                       state.scratch_mz.data(), t_count, cur_sign);
                        matrix_backup.set(r, sel_cols + 1, 1);
                    } else {
                        const int position = matrix_backup.num_rows();
                        const int r = matrix_backup.push_row();
                        matrix_backup.set_magic_packed(r, state.scratch_mx.data(),
                                                       state.scratch_mz.data(), t_count, cur_sign);
                        matrix_backup.set(r, sel_cols + 1 + position, 1);
                        nullspace_into(matrix_backup, state.kernel_scratch);
                    }
                    state.matrix = std::move(matrix_backup);
                }

                state.live.on_quantum_measurement(q_count, t_count, current_Pauli,   // [C5]
                                                   state.magic_blocks);
                if (state.dummy) {
                    outcome = qu_computing_dummy(current_Pauli, state.rng);
                } else {
                    if (!state.first_qm)
                        state.state_vector.clear();
                    if (state.magic_blocks.empty())
                        state.magic_blocks = blocks_from_tdg(t_count, state.tdg_indices);
                    state.comp.next_gates_feedback = meas.gates_feedback;
                    const int q_depth = meas.gates_feedback ? (d_in + 1) : 0;
                    state.comp.next_causal_depth = q_depth;
                    auto qr = measure_magic(state.sv_mode, state.rus_mode, q_count, t_count,
                                            current_Pauli, state.state_vector, state.lazy,
                                            state.comp, state.magic_blocks, state.rng);   // [#2]
                    outcome = qr.outcome;
                }
                m_depth = meas.gates_feedback ? (d_in + 1) : 0;
                state.first_qm = true;
                if (state.record_all_paulis) state.all_Paulis.push_back(current_Pauli);
                state.pipc_Paulis.push_back(std::move(current_Pauli));
                state.pipc_outcomes.push_back(outcome);
                state.pipc_fb_depth.push_back(m_depth);
                // Append packed magic words to cache (zero byte-unpack).
                state.packed_pipc_x.insert(state.packed_pipc_x.end(),
                                           state.scratch_mx.begin(), state.scratch_mx.begin() + wm);
                state.packed_pipc_z.insert(state.packed_pipc_z.end(),
                                           state.scratch_mz.begin(), state.scratch_mz.begin() + wm);
                state.packed_pipc_sign.push_back(cur_sign);

                if (state.ac_stats) state.ac_stats->record(AcStats::Cls::Independent, meas.num_if_lines > 0);
            }
        }
    }

    state.all_outcomes.push_back(outcome);
    if (meas.qubit_idx >= q_count) ++state.n_gadget_meas;   // [M5, item 1]
    if (meas.output)                                         // [item 1]
        state.output_idx.push_back(static_cast<int>(state.all_outcomes.size()) - 1);

    // Apply the measurement's conditional corrections to the tableau.
    // [magic fork] Generic: each correction fires iff all its condition bits are 1
    // (T: one S on outcome 1; T†: three S = S†; CCZ etc.: multi-bit conditions).
    if (meas.cbit >= 0) {
        if (static_cast<int>(state.cbits.size()) <= meas.cbit)
            state.cbits.resize(meas.cbit + 1, -1);
        state.cbits[meas.cbit] = static_cast<int8_t>(outcome);
        if (static_cast<int>(state.cbit_fb_depth.size()) <= meas.cbit)
            state.cbit_fb_depth.resize(meas.cbit + 1, 0);
        state.cbit_fb_depth[meas.cbit] = m_depth;
    }
    for (const auto& c : meas.corrections) {
        // Propagate structural causal feedback depth regardless of shot outcome.
        if (c.op != 'f') {
            int cd = m_depth;
            for (int b : c.cond) {
                if (b >= 0 && b < static_cast<int>(state.cbit_fb_depth.size()))
                    cd = std::max(cd, state.cbit_fb_depth[b]);
            }
            if (c.a >= 0 && c.a < static_cast<int>(state.q_fb_depth.size()))
                state.q_fb_depth[c.a] = std::max(state.q_fb_depth[c.a], cd);
            if (c.op == 'c' && c.b >= 0 && c.b < static_cast<int>(state.q_fb_depth.size())) {
                const int mx = std::max(state.q_fb_depth[c.a], state.q_fb_depth[c.b]);
                state.q_fb_depth[c.a] = state.q_fb_depth[c.b] = std::max(mx, cd);
            }
        }
        bool apply = true;
        for (int b : c.cond) {
            if (b >= static_cast<int>(state.cbits.size()) || state.cbits[b] < 0)
                throw std::logic_error("compiling_mbqc: correction depends on an unmeasured bit");
            if (state.cbits[b] != 1) { apply = false; break; }
        }
        if (!apply) continue;
        switch (c.op) {
            case 'h': state.tab.backward_h(c.a); break;
            case 's': state.tab.backward_s(c.a); break;
            case 'c': state.tab.backward_cx(c.a, c.b); break;
            case 'f': ++state.rus_failures; break;               // [M5] capped ladder
            default: throw std::logic_error("compiling_mbqc: bad correction op");
        }
    }
}

// ---------- MbqcPrefix & run_one_shot_mbqc ----------

MbqcPrefix build_mbqc_prefix(const MbqcPattern& pattern) {
    MbqcPrefix pref;
    const int n = pattern.q_count + pattern.t_count;
    pref.tab = CliffordTableau(n);
    const int n_gates = static_cast<int>(pattern.gates.size());
    const int first_meas_pos = pattern.measurements.empty()
                                   ? std::numeric_limits<int>::max()
                                   : pattern.measurements[0].circuit_pos;
    int gk = 0;
    while (gk < n_gates && pattern.gates[gk].circuit_pos < first_meas_pos) {
        const auto& g = pattern.gates[gk++];
        switch (g.op) {
            case 'h': pref.tab.backward_h(g.a); break;
            case 's': pref.tab.backward_s(g.a); break;
            case 'd': pref.tab.backward_sdg(g.a); break;
            case 'c': pref.tab.backward_cx(g.a, g.b); break;
            default:
                throw std::invalid_argument(
                    std::string("unsupported direct-simulation gate '") + g.op +
                    "' in legacy MBQC prefix executor (requires default CompactTableau)");
        }
    }
    pref.gate_end = gk;
    pref.valid = true;
    return pref;
}

static ShotResult run_one_shot_mbqc_impl(
        const MbqcPattern& pattern,
        bool dummy, int greedy_order, unsigned shot_seed,
        int shot_index, int paths_to_file, SvMode sv_mode,
        bool use_compact_rus,
        PbcStateMbqc* ws = nullptr,
        const MbqcPrefix* prefix = nullptr,
        bool compute_stats = true) {

    const int q_count = pattern.q_count;
    const int full_t  = pattern.t_count;

    // [P2.1, 2026-12-05] Dynamic RUS rung pool: instead of sizing the tableau, Paulis, and
    // BitMatrix to all statically reserved rungs (e.g., 53 * 20 = 1060 on tfim_8_4), allocate
    // dense magic slots 0..t_local-1 lazily as rungs actually execute.  If a rare shot exceeds
    // t_local, the caller cleanly retries with use_compact_rus = false (100% exact).
    int t_local = full_t;
    std::vector<int> orig_to_local;
    std::vector<int> orig_block_of;
    int next_local = 0;
    if (use_compact_rus) {
        const int base = std::max(1, pattern.uncond_magic_meas);
        t_local = std::min(full_t, std::max(64, 4 * base));
        if (t_local >= full_t) {
            use_compact_rus = false;
        } else {
            orig_to_local.assign(full_t, -1);
            orig_block_of.assign(full_t, -1);
            for (int bi = 0; bi < static_cast<int>(pattern.magic_blocks.size()); ++bi) {
                const auto& b = pattern.magic_blocks[bi];
                for (int u = 0; u < b.size; ++u) orig_block_of.at(b.first + u) = bi;
            }
        }
    }
    const int n = q_count + t_local;

    const bool use_prefix = (!use_compact_rus && prefix && prefix->valid && prefix->tab.n == n);
    PbcStateMbqc local_state(ws ? 0 : n);
    if (!ws) {
        local_state.comp.pivot_policy = pivot_policy_default();
        local_state.comp.pivot_max_age = pivot_max_age_default();
        local_state.comp.pivot_age_weight = pivot_age_weight_default();
        local_state.comp.pivot_horizon = pivot_horizon_default();
    }
    PbcStateMbqc& state = ws ? *ws : local_state;

    if (use_prefix) {
        state.tab.reset_from(prefix->tab);
    } else if (ws) {
        state.tab.reset_identity(n);
    }
    state.q_count      = q_count;
    state.t_count      = t_local;
    state.dummy        = dummy;
    state.greedy_order = greedy_order;
    state.count_rule   = false;
    state.ac_stats     = nullptr;
    state.first_qm     = false;
    state.n_gadget_meas = 0;
    state.rus_failures = 0;
    state.n_ac_steps   = 0;
    state.n_dd_steps   = 0;
    state.output_idx.clear();
    state.state_vector.clear();
    state.lazy = LazyMagicState{};
    state.comp.reset();
    state.live.reset();
    if (!use_compact_rus) {
        if (state.bound_pattern != &pattern) {
            state.tdg_indices  = pattern.tdg_indices;
            state.magic_blocks = pattern.magic_blocks;
            state.bound_pattern = &pattern;
        }
    } else {
        state.bound_pattern = nullptr;
        state.tdg_indices.clear();
        state.magic_blocks.clear();
        if (static_cast<int>(state.magic_blocks.capacity()) < t_local)
            state.magic_blocks.reserve(t_local);
    }
    state.cbits.assign(pattern.num_cbits, -1);
    state.q_fb_depth.assign(n, 0);
    state.cbit_fb_depth.assign(pattern.num_cbits, 0);
    state.pipc_fb_depth.assign(q_count, 0);
    state.rus_mode = pattern.rus_mode;                       // [M5]
    state.sv_mode = sv_mode;                                 // [#2]
    state.record_all_paulis = (shot_index < paths_to_file);  // [P3.1]
    const SvMode sv_eff = resolve_sv_mode(sv_mode, pattern.rus_mode);
    state.lazy_pipc = (greedy_order < 0 && !state.record_all_paulis &&
                       (dummy || sv_eff == SvMode::Compressed));
    state.rng.seed(shot_seed);

    state.matrix.reset(3 * t_local + 2);
    const int wm = (t_local + 63) / 64;
    state.packed_wm = wm;
    state.packed_full_w = state.tab.n_words();
    state.packed_pipc_x.clear();
    state.packed_pipc_z.clear();
    state.packed_pipc_full_x.clear();
    state.packed_pipc_full_z.clear();
    state.packed_pipc_sign.clear();
    state.reduced_pipc_cache.clear();
    state.all_Paulis.clear();

    if (state.lazy_pipc) {
        state.pipc_Paulis.clear();
        state.pipc_outcomes.assign(q_count, 0);
        state.all_outcomes.assign(q_count, 0);
    } else {
        auto [init_Paulis, init_outcomes] = initialize_lists(q_count, t_local);
        state.pipc_Paulis = std::move(init_Paulis);
        state.pipc_outcomes = init_outcomes;
        if (state.record_all_paulis) state.all_Paulis = state.pipc_Paulis;
        state.all_outcomes = std::move(init_outcomes);
    }

    bool overflow = false;
    auto map_q = [&](int orig_q) -> int {
        if (!use_compact_rus || orig_q < q_count) return orig_q;
        const int orig_j = orig_q - q_count;
        int lj = orig_to_local[orig_j];
        if (lj >= 0) return q_count + lj;
        const int bi = orig_block_of[orig_j];
        if (bi < 0) {
            if (next_local + 1 > t_local) { overflow = true; return -1; }
            lj = next_local++;
            orig_to_local[orig_j] = lj;
            state.magic_blocks.push_back(MagicBlock{GadgetKind::T, lj, 1, 0.0});
            return q_count + lj;
        }
        const MagicBlock& b = pattern.magic_blocks[bi];
        if (next_local + b.size > t_local) { overflow = true; return -1; }
        const int lfirst = next_local;
        next_local += b.size;
        for (int u = 0; u < b.size; ++u) orig_to_local[b.first + u] = lfirst + u;
        state.magic_blocks.push_back(MagicBlock{b.kind, lfirst, b.size, b.angle});
        return q_count + orig_to_local[orig_j];
    };

    auto apply_gate = [&](const MbqcGate& g) {
        switch (g.op) {
            case 'h': state.tab.backward_h(g.a); break;
            case 's': state.tab.backward_s(g.a); break;
            case 'd': state.tab.backward_sdg(g.a); break;
            case 'c': {
                const int tb = map_q(g.b);
                if (overflow) return;
                state.tab.backward_cx(g.a, tb);
                const int d = std::max(state.q_fb_depth[g.a], state.q_fb_depth[tb]);
                state.q_fb_depth[g.a] = d;
                state.q_fb_depth[tb] = d;
                break;
            }
            default:
                throw std::invalid_argument(
                    std::string("unsupported direct-simulation gate '") + g.op +
                    "' in legacy MBQC executor (requires default CompactTableau)");
        }
    };

    // [P2.1] Walk pre-parsed gates and measurements in circuit_pos order (zero per-shot
    // string parsing), retiring measured qubits once their last_use has passed.
    const int n_gates = static_cast<int>(pattern.gates.size());
    const int n_meas  = static_cast<int>(pattern.measurements.size());
    const bool has_last_use = static_cast<int>(pattern.last_use.size()) == q_count + full_t;
    int gk = use_prefix ? prefix->gate_end : 0;
    int mk = 0;
    while (gk < n_gates || mk < n_meas) {
        if (gk < n_gates && (mk >= n_meas || pattern.gates[gk].circuit_pos < pattern.measurements[mk].circuit_pos)) {
            apply_gate(pattern.gates[gk++]);
            if (overflow) return run_one_shot_mbqc_impl(pattern, dummy, greedy_order, shot_seed,
                                                        shot_index, paths_to_file, sv_mode, false,
                                                        ws, prefix, compute_stats);
        } else {
            const auto& m = pattern.measurements[mk++];
            bool run = true;
            for (int b : m.cond) {
                if (state.cbits[b] < 0)
                    throw std::logic_error("run_one_shot_mbqc: condition on an unmeasured bit");
                if (state.cbits[b] != 1) { run = false; break; }
            }
            if (!run) {
                if (m.cbit >= 0) state.cbits[m.cbit] = 0;    // skipped: bit stays 0
                continue;
            }
            if (!use_compact_rus) {
                compiling_mbqc(state, m);
                if (has_last_use && m.circuit_pos >= pattern.last_use[m.qubit_idx])
                    state.tab.retire_qubit(m.qubit_idx);
            } else {
                const int lq = map_q(m.qubit_idx);
                if (overflow) return run_one_shot_mbqc_impl(pattern, dummy, greedy_order, shot_seed,
                                                            shot_index, paths_to_file, sv_mode, false,
                                                            ws, prefix, compute_stats);
                MbqcMeasurement lm = m;
                lm.qubit_idx = lq;
                lm.corrections.clear();
                compiling_mbqc(state, lm);
                for (const auto& c : m.corrections) {
                    if (c.op != 'f') {
                        int cd = (m.cbit >= 0 && m.cbit < static_cast<int>(state.cbit_fb_depth.size()))
                            ? state.cbit_fb_depth[m.cbit] : 0;
                        for (int b : c.cond)
                            if (b >= 0 && b < static_cast<int>(state.cbit_fb_depth.size()))
                                cd = std::max(cd, state.cbit_fb_depth[b]);
                        if (c.a >= 0 && c.a < static_cast<int>(state.q_fb_depth.size()))
                            state.q_fb_depth[c.a] = std::max(state.q_fb_depth[c.a], cd);
                        if (c.op == 'c') {
                            const int ca = (c.a < q_count) ? c.a
                                : (c.a - q_count < static_cast<int>(orig_to_local.size()) && orig_to_local[c.a - q_count] >= 0
                                    ? q_count + orig_to_local[c.a - q_count] : -1);
                            const int cb = (c.b < q_count) ? c.b
                                : (c.b - q_count < static_cast<int>(orig_to_local.size()) && orig_to_local[c.b - q_count] >= 0
                                    ? q_count + orig_to_local[c.b - q_count] : -1);
                            if (ca >= 0 && ca < n && cb >= 0 && cb < n) {
                                const int mx = std::max(state.q_fb_depth[ca], state.q_fb_depth[cb]);
                                state.q_fb_depth[ca] = state.q_fb_depth[cb] = std::max(mx, cd);
                            }
                        }
                    }
                    bool apply = true;
                    for (int b : c.cond) {
                        if (b >= static_cast<int>(state.cbits.size()) || state.cbits[b] < 0)
                            throw std::logic_error("compiling_mbqc: correction depends on an unmeasured bit");
                        if (state.cbits[b] != 1) { apply = false; break; }
                    }
                    if (!apply) continue;
                    switch (c.op) {
                        case 'h': state.tab.backward_h(c.a); break;
                        case 's': state.tab.backward_s(c.a); break;
                        case 'c': {
                            const int ca = map_q(c.a);
                            const int cb = map_q(c.b);
                            if (overflow)
                                return run_one_shot_mbqc_impl(pattern, dummy, greedy_order, shot_seed,
                                                              shot_index, paths_to_file, sv_mode, false,
                                                              ws, prefix, compute_stats);
                            state.tab.backward_cx(ca, cb);
                            break;
                        }
                        case 'f': ++state.rus_failures; break;
                        default: throw std::logic_error("compiling_mbqc: bad correction op");
                    }
                }
                if (has_last_use && m.circuit_pos >= pattern.last_use[m.qubit_idx])
                    state.tab.retire_qubit(lq);
            }
        }
    }

    // Compute compiled circuit resources (Scheme 1) directly from packed 64-bit magic words
    // (64x faster than byte scans; skipped completely when compute_stats == false, e.g. Task 2 --cap).
    int shot_depth = 0;
    int shot_hs = 0;
    int shot_cx = 0;
    const int shot_measured = static_cast<int>(state.packed_pipc_sign.size());
    double shot_weight = 0;
    int shot_max_weight = 0;
    if (compute_stats) {
        const int p_wm = state.packed_wm;
        for (int p = 0; p < shot_measured; ++p) {
            const uint64_t* px = &state.packed_pipc_x[static_cast<size_t>(p) * p_wm];
            const uint64_t* pz = &state.packed_pipc_z[static_cast<size_t>(p) * p_wm];
            int nX = 0, nZ = 0, nY = 0;
            for (int w = 0; w < p_wm; ++w) {
                const uint64_t x = px[w], z = pz[w];
                nX += __builtin_popcountll(x & ~z);
                nZ += __builtin_popcountll(~x & z);
                nY += __builtin_popcountll(x & z);
            }
            const int w_tot = nX + nZ + nY;
            shot_cx    += w_tot;
            shot_hs    += 2 + 2 * nZ + 4 * nY;
            shot_depth += 3 + nX + 3 * nZ + 4 * nY;
            shot_weight += w_tot;
            if (w_tot > shot_max_weight) shot_max_weight = w_tot;
        }
    }

    // Build outcome bitstring from the output measurements (classical target in
    // c_stab), in processing order.  [item 1] by label, not by position.
    std::string outcome_str;
    outcome_str.reserve(state.output_idx.size());
    for (int j : state.output_idx)
        outcome_str.push_back(static_cast<char>('0' + state.all_outcomes[j]));

    // Detailed path info for first paths_to_file shots.
    std::string path_info;
    if (shot_index < paths_to_file) {
        std::ostringstream oss;
        oss << "\n* Shot number: " << shot_index << " (MBQC)\n";
        oss << "\n The general Pauli-based computation is:\n";
        for (int j = q_count;
             j < static_cast<int>(state.all_Paulis.size()); ++j) {
            oss << state.all_Paulis[j].to_string() << " | "
                << state.all_outcomes[j] << "\n";
        }
        oss << "\n The actual quantum computation is:\n";
        for (int j = q_count;
             j < static_cast<int>(state.pipc_Paulis.size()); ++j) {
            const auto& P = state.pipc_Paulis[j];
            std::string full = P.to_string();
            std::string reduced;
            reduced += full[0];
            for (int k = q_count + 1;
                 k < static_cast<int>(full.size()); ++k)
                reduced += full[k];
            oss << full << " | " << reduced << " | "
                << state.pipc_outcomes[j] << "\n";
        }
        oss << "\n The sequence of computational outcomes is:\n";
        for (int j : state.output_idx)                       // [item 1]
            oss << state.all_Paulis[j].to_string() << " | "
                << state.all_outcomes[j] << "\n";
        oss << "\n ----------------- End of shot " << shot_index
            << " -----------------\n";
        path_info = oss.str();
    }

    return {outcome_str,
            static_cast<double>(shot_depth),
            static_cast<double>(shot_hs),
            static_cast<double>(shot_cx),
            static_cast<double>(shot_measured),
            shot_weight,
            path_info,
            shot_max_weight,
            state.n_gadget_meas,
            state.rus_failures,
            state.comp.max_live,
            state.live.peak,
            state.n_ac_steps,                                // [P5]
            state.n_dd_steps,
            state.live.n_meas,
            static_cast<int>(state.all_outcomes.size()) - q_count};
}

static ShotResult run_one_shot_mbqc(
        const MbqcPattern& pattern,
        bool dummy, int greedy_order, unsigned shot_seed,
        int shot_index, int paths_to_file, SvMode sv_mode,
        PbcStateMbqc* ws = nullptr,
        const MbqcPrefix* prefix = nullptr,
        bool compute_stats = true) {
    LiveBackend* device = ws ? ws->comp.backend : nullptr;
    // A retry must never replay a partially executed device shot.
    struct ShotGuard {
        LiveBackend* device;
        ~ShotGuard() { if (device) device->end_shot(); }
    } guard{device};
    if (device) {
        if (dummy || resolve_sv_mode(sv_mode, pattern.rus_mode) != SvMode::Compressed)
            throw std::invalid_argument("live backend requires compressed execution");
        device->begin_shot();
    }
    const bool try_compact = !device && pattern.rus_mode && pattern.t_count > 64 &&
                             shot_index >= paths_to_file &&
                             resolve_sv_mode(sv_mode, pattern.rus_mode) != SvMode::Eager;
    return run_one_shot_mbqc_impl(pattern, dummy, greedy_order, shot_seed,
                                  shot_index, paths_to_file, sv_mode, try_compact,
                                  ws, prefix, compute_stats);
}

bool msi_has_direct_sim_ops(const MsiResult& msi) {
    for (const auto& line : msi.circuit_list) {
        if (starts_with(line, "rz(") || starts_with(line, "reset ") ||
            starts_with(line, "pauli_noise(")) {
            return true;
        }
    }
    return false;
}

static void write_b8_shots(const std::string& b8_path,
                           const std::vector<ShotResult>& shot_results,
                           int shots) {
    if (b8_path.empty() || shot_results.empty()) return;
    std::ofstream b8(b8_path, std::ios::binary | std::ios::trunc);
    if (!b8.is_open()) {
        throw std::runtime_error("Cannot open --out-b8 file: " + b8_path);
    }
    const size_t n_bits = shot_results[0].outcome_str.size();
    const size_t n_bytes = (n_bits + 7) / 8;
    std::vector<uint8_t> buf(n_bytes, 0);
    for (int shot = 0; shot < shots; ++shot) {
        std::fill(buf.begin(), buf.end(), uint8_t(0));
        const std::string& s = shot_results[shot].outcome_str;
        for (size_t b = 0; b < s.size(); ++b) {
            if (s[b] == '1') buf[b >> 3] |= static_cast<uint8_t>(1u << (b & 7));
        }
        b8.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n_bytes));
        if (!b8.good()) {
            throw std::runtime_error("Failed writing --out-b8 file: " + b8_path);
        }
    }
    b8.flush();
    b8.close();
    if (b8.fail()) {
        throw std::runtime_error("Failed closing --out-b8 file: " + b8_path);
    }
}

// ---------- run_pbc ----------

// Run one PBC shot and return its result. Pure function — no shared state.
static ShotResult run_one_shot(
        const std::vector<std::string>& clifford,
        int q_count, int t_count, int first_gate_index,
        const std::vector<MagicBlock>& magic_blocks,
        bool dummy, int greedy_order, unsigned shot_seed,
        int shot_index, int paths_to_file, SvMode sv_mode) {

    PbcState state;
    state.circuit_list = clifford;  // copy
    state.q_count = q_count;
    state.t_count = t_count;
    state.first_gate_index = first_gate_index;
    state.dummy = dummy;
    state.greedy_order = greedy_order;
    state.magic_blocks = magic_blocks;
    for (const auto& b : magic_blocks)                       // [M5]
        if (b.kind == GadgetKind::Rot) { state.rus_mode = true; break; }
    state.sv_mode = sv_mode;                                 // [#2]
    state.comp.pivot_policy = pivot_policy_default();
    state.comp.pivot_max_age = pivot_max_age_default();
    state.comp.pivot_age_weight = pivot_age_weight_default();
    state.comp.pivot_horizon = pivot_horizon_default();
    state.rng.seed(shot_seed);

    auto [init_Paulis, init_outcomes] = initialize_lists(q_count, t_count);
    state.pipc_Paulis = init_Paulis;
    state.pipc_outcomes = init_outcomes;
    state.reduced_pipc_cache.clear();
    state.all_Paulis = init_Paulis;
    state.all_outcomes = init_outcomes;

    // [item 1] One loop for every circuit: labelled measurements until no
    // unconditional measure line is left (ladders make the count random).
    while (has_measure_line(state.circuit_list)) {
        MeasureInfo mi;
        PauliOperator current =
            find_new_Pauli(state.circuit_list, q_count, t_count, &mi);
        compiling(state, current, mi);
    }

    // Compute compiled circuit resources (Scheme 1: auxiliary qubit).
    int shot_depth = 0;
    int shot_hs = 0;
    int shot_cx = 0;
    int shot_measured = static_cast<int>(state.pipc_Paulis.size()) - q_count;
    int nn = q_count + t_count;
    for (int p = q_count; p < static_cast<int>(state.pipc_Paulis.size()); ++p) {
        const auto& P = state.pipc_Paulis[p];
        int pauli_cx = 0;
        int pauli_hs = 2;
        int pauli_depth = 2;
        for (int j = 0; j < t_count; ++j) {
            int x = P.bin_vec[q_count + j];
            int z = P.bin_vec[nn + q_count + j];
            if (x == 1 && z == 0) {
                pauli_cx += 1;
                pauli_depth += 1;
            } else if (x == 0 && z == 1) {
                pauli_cx += 1;
                pauli_hs += 2;
                pauli_depth += 3;
            } else if (x == 1 && z == 1) {
                pauli_cx += 1;
                pauli_hs += 4;
                pauli_depth += 4;
            }
        }
        pauli_depth += 1;
        shot_depth += pauli_depth;
        shot_hs += pauli_hs;
        shot_cx += pauli_cx;
    }

    // Compute total magic weight of measured Paulis.
    double shot_weight = 0;
    int shot_max_weight = 0;
    for (int p = q_count; p < static_cast<int>(state.pipc_Paulis.size()); ++p) {
        int w = state.pipc_Paulis[p].magic_weight(q_count);
        shot_weight += w;
        shot_max_weight = std::max(shot_max_weight, w);
    }

    // Build outcome bitstring from the output measurements (classical target in
    // c_stab), in processing order.  [item 1] by label, not by position.
    std::string outcome_str;
    for (int j : state.output_idx)
        outcome_str += std::to_string(state.all_outcomes[j]);

    // Detailed path info for first paths_to_file shots.
    std::string path_info;
    if (shot_index < paths_to_file) {
        std::ostringstream oss;
        oss << "\n* Shot number: " << shot_index << "\n";
        oss << "\n The general Pauli-based computation is:\n";
        for (int j = q_count;
             j < static_cast<int>(state.all_Paulis.size()); ++j) {
            oss << state.all_Paulis[j].to_string() << " | "
                << state.all_outcomes[j] << "\n";
        }

        oss << "\n The actual quantum computation is:\n";
        for (int j = q_count;
             j < static_cast<int>(state.pipc_Paulis.size()); ++j) {
            const auto& P = state.pipc_Paulis[j];
            std::string full = P.to_string();
            std::string reduced;
            reduced += full[0];
            for (int k = q_count + 1;
                 k < static_cast<int>(full.size()); ++k)
                reduced += full[k];
            oss << full << " | " << reduced << " | "
                << state.pipc_outcomes[j] << "\n";
        }

        oss << "\n The sequence of computational outcomes is:\n";
        for (int j : state.output_idx)                       // [item 1]
            oss << state.all_Paulis[j].to_string() << " | "
                << state.all_outcomes[j] << "\n";
        oss << "\n ----------------- End of shot " << shot_index
            << " -----------------\n";
        path_info = oss.str();
    }

    return {outcome_str,
            static_cast<double>(shot_depth),
            static_cast<double>(shot_hs),
            static_cast<double>(shot_cx),
            static_cast<double>(shot_measured),
            shot_weight,
            path_info,
            shot_max_weight,
            state.n_gadget_meas,
            state.rus_failures,
            state.comp.max_live,
            state.live.peak,
            state.n_ac_steps,                                // [P5]
            state.n_dd_steps,
            state.live.n_meas,
            static_cast<int>(state.all_outcomes.size() - init_outcomes.size())};
}

PbcResult run_pbc_prebuilt(const std::string& file_loc,
                  const std::string& input_file_name,
                  const std::string& clifford_file_name,
                  const std::string& output_file_name,
                  const std::string& resources_file_name,
                  int shots,
                  int paths_to_file,
                  bool dummy,
                  int greedy_order,
                  unsigned seed,
                  int num_threads,
                  bool use_h_gadget,
                  int rus_cap,
                  SvMode sv_mode,
                  const MsiResult* prebuilt) {
    namespace fs = std::filesystem;
    const auto compile_start = std::chrono::steady_clock::now();

    // STEP 1: Gadgetize the input circuit.
    // [review 2026-12-05, P1.2] gadgetized by the caller already, or here
    MsiResult msi_here;
    if (!prebuilt) {
        QuCirc qc(file_loc, input_file_name);
        qc.set_rus_cap(rus_cap);             // [M5]
        msi_here = qc.msi_circuit(file_loc, clifford_file_name, use_h_gadget);
    }
    const MsiResult& msi = prebuilt ? *prebuilt : msi_here;
    // [#2] statevector representation actually used
    const SvMode sv_eff = resolve_sv_mode(sv_mode, msi.n_rot > 0);
    if (!dummy && sv_eff == SvMode::Eager && msi.n_rot > 0)
        throw std::runtime_error("--sv-mode eager would hold all " +
                                 std::to_string(msi.t_count) +
                                 " magic qubits reserved by RUS ladders; use compressed or lazy");
    if (!dummy && sv_eff == SvMode::Eager && msi.t_count + 1 > COMPRESSED_MAX_LIVE)
        throw std::runtime_error("--sv-mode eager needs " + std::to_string(msi.t_count + 1) +
                                 " dense qubits, more than " + std::to_string(COMPRESSED_MAX_LIVE) +
                                 " (use compressed or --dummy)");
    if (msi_has_direct_sim_ops(msi))
        throw std::invalid_argument(
            "direct rotations (--sim-direct-rz), mid-circuit reset, and stochastic Pauli noise "
            "require default Task 1 CompactTableau (--mbqc, compressed mode, without --legacy-string)");
    const auto& clifford = msi.circuit_list;
    int q_count = msi.q_count;
    int t_count = msi.t_count;
    int cx_count = msi.cx_count;
    int hs_count = msi.hs_count;
    int nr_mmts = msi.nr_mmts;
    const auto& magic_blocks = msi.magic_blocks;

    // Find the index of the first gate in the gadgetized circuit.
    int first_gate_index = 0;
    for (int i = 0; i < static_cast<int>(clifford.size()); ++i) {
        if (starts_with(clifford[i], "h ") || starts_with(clifford[i], "s ") ||
            starts_with(clifford[i], "cx ")) {
            first_gate_index = i;
            break;
        }
    }

    // Create output directory only when caller requested file outputs or provided a directory.
    const bool write_disk_outputs = !file_loc.empty() || !output_file_name.empty() ||
                                    !resources_file_name.empty() || paths_to_file > 0;
    std::string output_dir = file_loc + "output";
    if (write_disk_outputs) fs::create_directories(output_dir);

    // Pre-compute per-shot seeds for determinism regardless of thread count.
    std::vector<unsigned> shot_seeds(shots);
    if (seed == 0) {
        std::random_device rd;
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = rd();
    } else {
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = mix_shot_seed(seed, i);
    }

    // Dephased skeleton counts from the compiled circuit.
    const SkeletonCounts skel =
        use_h_gadget ? SkeletonCounts{} : dephased_skeleton_counts(msi.circuit_list, q_count);

    // Probe shot: dummy outcomes, own seed, before anything is allocated.
    const int live_probe = run_one_shot(clifford, q_count, t_count, first_gate_index, magic_blocks,
                                        true, greedy_order, shot_seeds.empty() ? 1u : shot_seeds[0],
                                        shots, 0, sv_mode).live_peak;
    if (!dummy && sv_eff == SvMode::Compressed && live_probe > COMPRESSED_MAX_LIVE)
        throw std::runtime_error("statevector mode (compressed): the live magic register "
                                 "needs " + std::to_string(live_probe) + " qubits, more than " +
                                 std::to_string(COMPRESSED_MAX_LIVE) + " (use --dummy)");

    const auto compile_end = std::chrono::steady_clock::now();
    const double compile_time =
        std::chrono::duration<double>(compile_end - compile_start).count();
    auto wall_start = std::chrono::steady_clock::now();

    // Collect results from all shots.
    std::vector<ShotResult> shot_results(shots);

    int nthreads = std::max(1, std::min(num_threads, shots));

    // [review 2026-12-05, bug 7] One loop for both cases: run_in_blocks runs it inline for
    // one thread, else on the same static block partition as before; a worker's exception
    // is rethrown here after the join (it used to end the process in std::terminate).
    run_in_blocks(shots, nthreads, [&](int shot) {
        shot_results[shot] = run_one_shot(
            clifford, q_count, t_count, first_gate_index,
            magic_blocks, dummy, greedy_order, shot_seeds[shot],
            shot, paths_to_file, sv_mode);
    });

    auto wall_end = std::chrono::steady_clock::now();
    double total_time =
        std::chrono::duration<double>(wall_end - wall_start).count();

    // Merge results.
    std::map<std::string, int> results;
    double sum_compiled_depth = 0;
    double sum_compiled_hs = 0;
    double sum_compiled_cx = 0;
    double sum_num_measured = 0;
    double sum_magic_weight = 0;
    int max_magic_weight = 0;
    double sum_gadget_meas = 0;              // [M5]
    int rus_failures = 0;
    int rus_failed_shots = 0;
    std::map<int, int> measured_hist;
    int meas_ne_gadget = 0;
    int sv_max_live = 0;                     // [#2]
    int live_min = 0, live_max = 0, live_mismatch = 0;   // [C5]
    int skel_mismatch = 0;                                // [P5]
    const bool rus = msi.n_rus_qubits > 0;
    const std::string& b8_path = out_b8_path_default();
    write_b8_shots(b8_path, shot_results, shots);

    for (int shot = 0; shot < shots; ++shot) {
        const auto& sr = shot_results[shot];
        if (b8_path.empty()) results[sr.outcome_str]++;
        sum_compiled_depth += sr.compiled_depth;
        sum_compiled_hs += sr.compiled_hs;
        sum_compiled_cx += sr.compiled_cx;
        sum_num_measured += sr.num_measured;
        sum_magic_weight += sr.sum_magic_weight;
        max_magic_weight = std::max(max_magic_weight, sr.max_magic_weight);
        sum_gadget_meas += sr.gadget_meas;
        rus_failures += sr.rus_failures;
        if (sr.rus_failures > 0) ++rus_failed_shots;
        measured_hist[static_cast<int>(sr.num_measured)]++;
        if (rus && static_cast<int>(sr.num_measured) != sr.gadget_meas) ++meas_ne_gadget;
        sv_max_live = std::max(sv_max_live, sr.sv_max_live);
        live_min = (shot == 0) ? sr.live_peak : std::min(live_min, sr.live_peak);   // [C5]
        live_max = std::max(live_max, sr.live_peak);
        if (!dummy && sv_eff == SvMode::Compressed && sr.live_peak != sr.sv_max_live)
            ++live_mismatch;
        if (skel.valid) {                                 // [P5] Proposition 5, this shot
            const int g = sr.gadget_meas, m = sr.n_proc - g;
            if (sr.n_ac != skel.A || sr.n_dd != skel.D || m != skel.m ||
                sr.n_q != g - skel.offset)
                ++skel_mismatch;
        }
    }

    // Compiled circuit averages.
    double avg_compiled_depth = sum_compiled_depth / shots;
    double avg_compiled_hs = sum_compiled_hs / shots;
    double avg_compiled_cx = sum_compiled_cx / shots;
    double avg_num_measured = sum_num_measured / shots;
    double avg_magic_weight = (sum_num_measured > 0) ? sum_magic_weight / sum_num_measured : 0;
    int compiled_qubits = t_count + 1;  // Scheme 1

    // Write compilation-data output file.
    {
        std::ofstream comp_file(output_dir + "/" + output_file_name + ".txt");
        comp_file << "PBC C++ compilation (" << (dummy ? "dummy" : "statevector")
                  << " simulator, " << nthreads << " thread"
                  << (nthreads > 1 ? "s" : "") << ")\n";
        comp_file << "Total number of shots: " << shots << "\n";
        comp_file << "Number of shots recorded in this file: " << paths_to_file << "\n\n";

        for (int shot = 0; shot < paths_to_file && shot < shots; ++shot) {
            comp_file << shot_results[shot].path_info;
        }
    }

    // Write resources file.
    {
        std::ofstream res(output_dir + "/" + resources_file_name + ".txt");
        res << "Resources of the original quantum circuit:\n\n";
        res << "Total number of qubits: " << q_count << "\n";
        if (msi.n_cs + msi.n_ccz + msi.n_rot + msi.n_rot_input > 0) {
            res << "Total number of T gates: " << msi.n_t << "\n";
            res << "Total number of CS gates: " << msi.n_cs << "\n";
            res << "Total number of CCZ gates: " << msi.n_ccz << "\n";
            if (msi.n_rot_input > 0) {           // [M5]
                res << "Total number of arbitrary-angle rotations: " << msi.n_rot;
                if (msi.n_rot != msi.n_rot_input)   // [2026-12-02] rotation merging
                    res << " (input: " << msi.n_rot_input
                        << "; the others merged or dropped by the T-count optimizer)";
                res << "\n";
                res << "Magic qubits reserved by RUS ladders: " << msi.n_rus_qubits << "\n";
            }
            res << "Total number of magic qubits: " << t_count << "\n";
        } else {
            res << "Total number of T gates: " << t_count << "\n";
        }
        res << "Total number of CNOT gates: " << cx_count << "\n";
        res << "Total number of H+S gates: " << hs_count << "\n";
        res << "Total number of Clifford gates: " << cx_count + hs_count << "\n\n";
        res << "----- Resources of the compiled computation (Scheme 1): -----\n";
        res << "Total number of qubits: " << compiled_qubits << "\n";
        res << "Average actually measured Paulis: " << avg_num_measured << "\n";
        res << "Average depth: " << avg_compiled_depth << "\n";
        res << "Average single-qubit (H+S) gates: " << avg_compiled_hs << "\n";
        res << "Average CNOT gates: " << avg_compiled_cx << "\n";
        if (msi.n_rot > 0) {                     // [M5]
            res << "Average gadget measurements per shot: " << sum_gadget_meas / shots << "\n";
            res << "RUS failures (capped ladders, all shots): " << rus_failures << "\n";
        }
        // [#2] reported with rotations or an explicit --sv-mode; otherwise the
        // inherited resources file is unchanged
        // [C5] also in dummy mode: the size a statevector run would need
        if (rus || sv_mode != SvMode::Auto)
            res << "Live magic register of the compressed statevector (probe shot, "
                   "before the shots): " << live_probe << " qubits\n";
        if (skel.valid && (rus || sv_mode != SvMode::Auto))   // [P5]
            res << "Dephased skeleton (report Proposition 5): A = " << skel.A
                << " anti-commuting, D = " << skel.D << " dependent or deterministic "
                   "measurements per shot; quantum measurements r = g - " << skel.offset
                << " (q - m - s, s = " << skel.s << "); shots that differ: "
                << skel_mismatch << "\n";
        if (!dummy && sv_eff == SvMode::Compressed && (rus || sv_mode != SvMode::Auto))
            res << "Statevector: compressed magic register, largest live register "
                   "(all shots): " << sv_max_live << " qubits\n";
        res << "\n";
        res << "Total runtime: " << total_time << "s (" << shots << " shots, "
            << nthreads << " thread" << (nthreads > 1 ? "s" : "") << ")\n";
        res << "Classical runtime per shot: " << total_time / shots << "s\n";
    }

    // Write histogram JSON when disk outputs are enabled.
    if (write_disk_outputs) {
        std::string name = input_file_name;
        if (name.size() >= 5 && name.substr(name.size() - 5) == ".qasm")
            name = name.substr(0, name.size() - 5);
        std::ofstream histo(output_dir + "/Histogram_results-" + name + ".txt");
        histo << "{";
        bool first = true;
        for (const auto& [key, val] : results) {
            if (!first) histo << ", ";
            histo << "\"" << key << "\": " << val;
            first = false;
        }
        histo << "}";
    }

    PbcResult result;
    result.compile_time_s = compile_time;
    result.n_t = msi.n_t;
    result.n_cs = msi.n_cs;
    result.n_ccz = msi.n_ccz;
    result.n_rot = msi.n_rot;                // [M5]
    result.n_rot_input = msi.n_rot_input;    // [2026-12-02]
    result.rus_ladder_len = msi.rus_ladder_len;
    result.n_rus_qubits = msi.n_rus_qubits;
    result.avg_gadget_meas = sum_gadget_meas / shots;
    result.rus_failures = rus_failures;
    result.rus_failed_shots = rus_failed_shots;
    result.rus_cap_used = rus_cap;
    result.measured_hist = measured_hist;
    result.shots_meas_ne_gadget = meas_ne_gadget;
    result.sv_mode = sv_eff;                 // [#2]
    result.sv_max_live = sv_max_live;
    result.live_probe = live_probe;          // [C5]
    result.live_min = live_min;
    result.live_max = live_max;
    result.shots_live_mismatch = live_mismatch;
    result.skel = skel;                                   // [P5]
    result.shots_skel_mismatch = skel_mismatch;
    result.histogram = results;
    result.q_count = q_count;
    result.t_count = t_count;
    result.cx_count = cx_count;
    result.hs_count = hs_count;
    result.nr_mmts = nr_mmts;
    result.total_time_s = total_time;
    result.compiled_depth = avg_compiled_depth;
    result.compiled_hs = avg_compiled_hs;
    result.compiled_cx = avg_compiled_cx;
    result.compiled_qubits = compiled_qubits;
    result.num_measured = avg_num_measured;
    result.avg_magic_weight = avg_magic_weight;
    result.max_magic_weight = max_magic_weight;
    return result;
}

// ---------- run_pbc_1wqc ----------

// Per-shot result for 1WQC mode, extends ShotResult with weight tracking.
struct Shot1wqcResult {
    ShotResult base;
    double sum_gm_weight;   // sum of magic weights for GM Paulis
    int    num_gm;          // number of GMs that were actually measured (independent)
    double sum_cm_weight;   // sum of magic weights for CM Paulis
    int    num_cm;          // number of CMs that were actually measured (independent)
    // Per-measurement magic weights (before greedy), in processing order.
    // Entry j corresponds to the j-th measurement in the MeasurementOrder.
    // Weight is -1 if the Pauli was dependent (not actually measured).
    std::vector<int> per_meas_weight;
    // Pre-greedy magic weights (weight of the Pauli as extracted by
    // find_targeted_Pauli, before any greedy reduction).
    std::vector<int> per_meas_weight_pre_greedy;
};

// Run one PBC shot with 1WQC measurement reordering.
// [2026-12-02] True if a measure line writes the output register c_stab.
static bool writes_output(const std::string& measure_line) {
    return measure_line.find("-> c_stab[") != std::string::npos;
}

// [2026-12-02] The output bits are the measurements that write c_stab, in the
// order of their measure lines (the convention of every other pipeline);
// result[i] = position in the 1WQC processing order of the i-th of them.  Before,
// 1WQC built the output by qubit index from every non-gadget measurement: bits came
// out in qubit order (reversed w.r.t. the other pipelines when the circuit measures
// q[2], q[1], q[0]) and the H-gadget's auxiliary measurement added a bit.
static std::vector<int> output_positions_1wqc(const std::vector<std::string>& clifford,
                                              const MeasurementOrder& mo) {
    std::unordered_map<std::string, int> jj_of;
    for (int jj = 0; jj < static_cast<int>(mo.order.size()); ++jj)
        jj_of.emplace(mo.order[jj], jj);
    std::vector<int> out;
    for (const auto& line : clifford) {
        if (!starts_with(line, "measure ") || !writes_output(line)) continue;
        auto it = jj_of.find(line);
        if (it == jj_of.end())
            throw std::logic_error("1WQC: output measurement missing from the order: " + line);
        out.push_back(it->second);
    }
    return out;
}

static Shot1wqcResult run_one_shot_1wqc(
        const std::vector<std::string>& clifford,
        int q_count, int t_count, int first_gate_index, int nr_mmts,
        const std::vector<int>& tdg_indices,
        bool dummy, int greedy_order, unsigned shot_seed,
        int shot_index, int paths_to_file,
        const MeasurementOrder& meas_order,
        const std::vector<int>& out_jj) {

    PbcState state;
    state.circuit_list = clifford;  // copy
    state.q_count = q_count;
    state.t_count = t_count;
    state.first_gate_index = first_gate_index;
    state.dummy = dummy;
    state.greedy_order = greedy_order;
    state.tdg_indices = tdg_indices;
    state.rng.seed(shot_seed);

    auto [init_Paulis, init_outcomes] = initialize_lists(q_count, t_count);
    state.pipc_Paulis = init_Paulis;
    state.pipc_outcomes = init_outcomes;
    state.reduced_pipc_cache.clear();
    state.all_Paulis = init_Paulis;
    state.all_outcomes = init_outcomes;

    // Track magic weights per measurement type.
    double sum_gm_weight = 0;
    int num_gm_measured = 0;
    double sum_cm_weight = 0;
    int num_cm_measured = 0;
    std::vector<int> per_meas_weight(nr_mmts, -1);
    std::vector<int> per_meas_weight_pre_greedy(nr_mmts, -1);

    for (int j = 0; j < nr_mmts; ++j) {
        int pipc_size_before = static_cast<int>(state.pipc_Paulis.size());

        PauliOperator current = find_targeted_Pauli(
            state.circuit_list, q_count, t_count, meas_order.order[j]);

        // Record pre-greedy magic weight (before compiling_targeted applies greedy).
        int pre_greedy_w = current.magic_weight(q_count);
        per_meas_weight_pre_greedy[j] = pre_greedy_w;

        compiling_targeted(state, current,
                           meas_order.if_lines_per_measurement[j],
                           meas_order.is_gadget[j]);

        // If a new Pauli was added to pipc_Paulis, it was actually measured.
        if (static_cast<int>(state.pipc_Paulis.size()) > pipc_size_before) {
            const auto& P = state.pipc_Paulis.back();
            int w = P.magic_weight(q_count);
            per_meas_weight[j] = w;
            if (meas_order.is_gadget[j]) {
                sum_gm_weight += w;
                num_gm_measured++;
            } else {
                sum_cm_weight += w;
                num_cm_measured++;
            }
        }
    }

    // Compute compiled circuit resources (Scheme 1), same as run_one_shot.
    int shot_depth = 0;
    int shot_hs = 0;
    int shot_cx = 0;
    int shot_measured = static_cast<int>(state.pipc_Paulis.size()) - q_count;
    int nn = q_count + t_count;
    for (int p = q_count; p < static_cast<int>(state.pipc_Paulis.size()); ++p) {
        const auto& P = state.pipc_Paulis[p];
        int pauli_cx = 0;
        int pauli_hs = 2;
        int pauli_depth = 2;
        for (int jj = 0; jj < t_count; ++jj) {
            int x = P.bin_vec[q_count + jj];
            int z = P.bin_vec[nn + q_count + jj];
            if (x == 1 && z == 0) {
                pauli_cx += 1;
                pauli_depth += 1;
            } else if (x == 0 && z == 1) {
                pauli_cx += 1;
                pauli_hs += 2;
                pauli_depth += 3;
            } else if (x == 1 && z == 1) {
                pauli_cx += 1;
                pauli_hs += 4;
                pauli_depth += 4;
            }
        }
        pauli_depth += 1;
        shot_depth += pauli_depth;
        shot_hs += pauli_hs;
        shot_cx += pauli_cx;
    }

    // Build outcome bitstring from the output measurements, in the order of their
    // measure lines (out_jj, see output_positions_1wqc); measurement reordering puts
    // them anywhere in the processing sequence.  all_outcomes: first q_count are
    // init, then nr_mmts appended in processing order.
    std::string outcome_str;
    for (int jj : out_jj)
        outcome_str += static_cast<char>('0' + state.all_outcomes[q_count + jj]);

    // Detailed path info for first paths_to_file shots.
    std::string path_info;
    if (shot_index < paths_to_file) {
        std::ostringstream oss;
        oss << "\n* Shot number: " << shot_index << " (1WQC)\n";
        oss << "\n The general Pauli-based computation is:\n";
        for (int jj = q_count;
             jj < static_cast<int>(state.all_Paulis.size()); ++jj) {
            oss << state.all_Paulis[jj].to_string() << " | "
                << state.all_outcomes[jj] << "\n";
        }

        oss << "\n The actual quantum computation is:\n";
        for (int jj = q_count;
             jj < static_cast<int>(state.pipc_Paulis.size()); ++jj) {
            const auto& P = state.pipc_Paulis[jj];
            std::string full = P.to_string();
            std::string reduced;
            reduced += full[0];
            for (int k = q_count + 1;
                 k < static_cast<int>(full.size()); ++k)
                reduced += full[k];
            oss << full << " | " << reduced << " | "
                << state.pipc_outcomes[jj] << "\n";
        }

        oss << "\n The sequence of computational outcomes is:\n";
        for (int jj = 0; jj < nr_mmts; ++jj) {
            // [2026-12-02] output measurements only (was: every non-gadget one),
            // in processing order
            if (writes_output(meas_order.order[jj])) {
                oss << state.all_Paulis[q_count + jj].to_string() << " | "
                    << state.all_outcomes[q_count + jj] << "\n";
            }
        }
        oss << "\n ----------------- End of shot " << shot_index
            << " -----------------\n";
        path_info = oss.str();
    }

    ShotResult sr = {outcome_str,
                     static_cast<double>(shot_depth),
                     static_cast<double>(shot_hs),
                     static_cast<double>(shot_cx),
                     static_cast<double>(shot_measured),
                     sum_gm_weight + sum_cm_weight,
                     path_info,
                     0, 0, 0, 0, state.live.peak};   // [C5]

    return {sr, sum_gm_weight, num_gm_measured,
            sum_cm_weight, num_cm_measured,
            per_meas_weight, per_meas_weight_pre_greedy};
}

PbcResult run_pbc_1wqc_prebuilt(const std::string& file_loc,
                       const std::string& input_file_name,
                       const std::string& clifford_file_name,
                       const std::string& output_file_name,
                       const std::string& resources_file_name,
                       ProcessingOrder order,
                       int shots,
                       int paths_to_file,
                       bool dummy,
                       int greedy_order,
                       unsigned seed,
                       int num_threads,
                       bool use_h_gadget,
                       const MsiResult* prebuilt) {
    namespace fs = std::filesystem;

    // STEP 1: Gadgetize the input circuit.
    // [review 2026-12-05, P1.2] gadgetized by the caller already, or here
    MsiResult msi_here;
    if (!prebuilt) {
        QuCirc qc(file_loc, input_file_name);
        msi_here = qc.msi_circuit(file_loc, clifford_file_name, use_h_gadget);
    }
    const MsiResult& msi = prebuilt ? *prebuilt : msi_here;
    require_t_only(msi, "1WQC pre-compilation (--precompile)");
    // [review 2026-12-05, bug 2] The 1WQC orderings know two kinds of measurement only: T
    // gadgets (with their if(c_magic[k]==1) corrections) and computational measurements
    // "without if-lines" (onewqc.cpp, emit_comp_meas).  An auxiliary measurement into c_aux
    // (free-group pass: --free-groups / --two-sided / --reorder; --free-gadgets on a reduced
    // CS/CCZ block) was taken for a computational one and its if(c_aux[..]==1) Cliffords were
    // dropped without a word: wrong histograms (P(1) = 0.50 for 0.25 on a 2-qubit example).
    if (msi.n_aux > 0)
        throw std::invalid_argument(
            "1WQC pre-compilation (--precompile) does not support the " +
            std::to_string(msi.n_aux) + " auxiliary measurement(s) into c_aux made by "
            "--free-groups / --two-sided / --reorder / --free-gadgets (their conditioned "
            "Cliffords would be dropped); use the default pipeline, --mbqc or --o1");
    const auto& clifford = msi.circuit_list;
    int q_count = msi.q_count;
    int t_count = msi.t_count;
    int cx_count = msi.cx_count;
    int hs_count = msi.hs_count;
    int nr_mmts = msi.nr_mmts;
    const auto& tdg_indices = msi.tdg_indices;

    // Find the index of the first gate in the gadgetized circuit.
    int first_gate_index = 0;
    for (int i = 0; i < static_cast<int>(clifford.size()); ++i) {
        if (starts_with(clifford[i], "h ") || starts_with(clifford[i], "s ") ||
            starts_with(clifford[i], "cx ")) {
            first_gate_index = i;
            break;
        }
    }

    // STEP 2: 1WQC dependency analysis and measurement reordering.
    auto gadgets = extract_gadget_info(clifford, q_count, t_count);
    auto comp_meas = extract_comp_meas_info(clifford, q_count, t_count, gadgets);
    auto layers = compute_layers(gadgets, comp_meas, t_count);
    auto meas_order = build_measurement_order(gadgets, comp_meas, layers, order);
    const std::vector<int> out_jj = output_positions_1wqc(clifford, meas_order);  // [2026-12-02]

    // Create output directory only when caller requested file outputs or provided a directory.
    const bool write_disk_outputs = !file_loc.empty() || !output_file_name.empty() ||
                                    !resources_file_name.empty() || paths_to_file > 0;
    std::string output_dir = file_loc + "output";
    if (write_disk_outputs) fs::create_directories(output_dir);

    // Pre-compute per-shot seeds for determinism regardless of thread count.
    std::vector<unsigned> shot_seeds(shots);
    if (seed == 0) {
        std::random_device rd;
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = rd();
    } else {
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = mix_shot_seed(seed, i);
    }

    auto wall_start = std::chrono::steady_clock::now();

    // Collect results from all shots.
    std::vector<Shot1wqcResult> shot_results(shots);

    int nthreads = std::max(1, std::min(num_threads, shots));

    // [review 2026-12-05, bug 7] One loop for both cases: run_in_blocks runs it inline for
    // one thread, else on the same static block partition as before; a worker's exception
    // is rethrown here after the join (it used to end the process in std::terminate).
    run_in_blocks(shots, nthreads, [&](int shot) {
        shot_results[shot] = run_one_shot_1wqc(
            clifford, q_count, t_count, first_gate_index, nr_mmts,
            tdg_indices, dummy, greedy_order, shot_seeds[shot],
            shot, paths_to_file, meas_order, out_jj);
    });

    auto wall_end = std::chrono::steady_clock::now();
    double total_time =
        std::chrono::duration<double>(wall_end - wall_start).count();

    // Merge results.
    std::map<std::string, int> results;
    double sum_compiled_depth = 0;
    double sum_compiled_hs = 0;
    double sum_compiled_cx = 0;
    double sum_num_measured = 0;
    double total_gm_weight = 0;
    int total_gm_count = 0;
    double total_cm_weight = 0;
    int total_cm_count = 0;

    for (int shot = 0; shot < shots; ++shot) {
        const auto& sr = shot_results[shot];
        results[sr.base.outcome_str]++;
        sum_compiled_depth += sr.base.compiled_depth;
        sum_compiled_hs += sr.base.compiled_hs;
        sum_compiled_cx += sr.base.compiled_cx;
        sum_num_measured += sr.base.num_measured;
        total_gm_weight += sr.sum_gm_weight;
        total_gm_count += sr.num_gm;
        total_cm_weight += sr.sum_cm_weight;
        total_cm_count += sr.num_cm;
    }

    // Compiled circuit averages.
    double avg_compiled_depth = sum_compiled_depth / shots;
    double avg_compiled_hs = sum_compiled_hs / shots;
    double avg_compiled_cx = sum_compiled_cx / shots;
    double avg_num_measured = sum_num_measured / shots;
    int compiled_qubits = t_count + 1;  // Scheme 1

    // 1WQC metrics.
    double avg_gm_weight = (total_gm_count > 0) ? total_gm_weight / total_gm_count : 0;
    double avg_cm_weight = (total_cm_count > 0) ? total_cm_weight / total_cm_count : 0;
    double avg_weight = (total_gm_count + total_cm_count > 0)
        ? (total_gm_weight + total_cm_weight) / (total_gm_count + total_cm_count)
        : 0;

    // Order name for output.
    const char* order_name = (order == ProcessingOrder::O1) ? "O1" :
                             (order == ProcessingOrder::O2) ? "O2" : "O3";

    // Write compilation-data output file.
    {
        std::ofstream comp_file(output_dir + "/" + output_file_name + ".txt");
        comp_file << "PBC C++ compilation with 1WQC pre-compilation (order "
                  << order_name << ", "
                  << (dummy ? "dummy" : "statevector")
                  << " simulator, " << nthreads << " thread"
                  << (nthreads > 1 ? "s" : "") << ")\n";
        comp_file << "Total number of shots: " << shots << "\n";
        comp_file << "Number of shots recorded in this file: " << paths_to_file << "\n";
        comp_file << "1WQC layers (d_1W): " << layers.num_layers << "\n\n";

        for (int shot = 0; shot < paths_to_file && shot < shots; ++shot) {
            comp_file << shot_results[shot].base.path_info;
        }
    }

    // Write resources file.
    {
        std::ofstream res(output_dir + "/" + resources_file_name + ".txt");
        res << "Resources of the original quantum circuit:\n\n";
        res << "Total number of qubits: " << q_count << "\n";
        res << "Total number of T gates: " << t_count << "\n";
        res << "Total number of CNOT gates: " << cx_count << "\n";
        res << "Total number of H+S gates: " << hs_count << "\n";
        res << "Total number of Clifford gates: " << cx_count + hs_count << "\n\n";
        res << "----- Resources of the compiled computation (Scheme 1, 1WQC "
            << order_name << "): -----\n";
        res << "Total number of qubits: " << compiled_qubits << "\n";
        res << "Average actually measured Paulis: " << avg_num_measured << "\n";
        res << "Average depth: " << avg_compiled_depth << "\n";
        res << "Average single-qubit (H+S) gates: " << avg_compiled_hs << "\n";
        res << "Average CNOT gates: " << avg_compiled_cx << "\n\n";
        res << "1WQC pre-compilation metrics:\n";
        res << "  Processing order: " << order_name << "\n";
        res << "  Measurement layers (d_1W): " << layers.num_layers << "\n";
        res << "  Average GM magic weight: " << avg_gm_weight << "\n";
        res << "  Average CM magic weight: " << avg_cm_weight << "\n";
        res << "  Average overall magic weight: " << avg_weight << "\n\n";
        res << "Total runtime: " << total_time << "s (" << shots << " shots, "
            << nthreads << " thread" << (nthreads > 1 ? "s" : "") << ")\n";
        res << "Classical runtime per shot: " << total_time / shots << "s\n";
    }

    // Write histogram JSON when disk outputs are enabled.
    if (write_disk_outputs) {
        std::string name = input_file_name;
        if (name.size() >= 5 && name.substr(name.size() - 5) == ".qasm")
            name = name.substr(0, name.size() - 5);
        std::ofstream histo(output_dir + "/Histogram_results-" + name + ".txt");
        histo << "{";
        bool first = true;
        for (const auto& [key, val] : results) {
            if (!first) histo << ", ";
            histo << "\"" << key << "\": " << val;
            first = false;
        }
        histo << "}";
    }

    PbcResult result;
    result.histogram = results;
    result.q_count = q_count;
    result.t_count = t_count;
    result.cx_count = cx_count;
    result.hs_count = hs_count;
    result.nr_mmts = nr_mmts;
    result.total_time_s = total_time;
    result.compiled_depth = avg_compiled_depth;
    result.compiled_hs = avg_compiled_hs;
    result.compiled_cx = avg_compiled_cx;
    result.compiled_qubits = compiled_qubits;
    result.num_measured = avg_num_measured;
    result.avg_magic_weight = avg_weight;
    result.precomp_num_layers = layers.num_layers;
    result.precomp_avg_gm_weight = avg_gm_weight;
    result.precomp_avg_cm_weight = avg_cm_weight;
    result.precomp_avg_weight = avg_weight;
    result.precomp_order = order;
    return result;
}

// ---------- run_pbc_mbqc ----------

PbcResult run_pbc_mbqc_prebuilt(const std::string& file_loc,
                        const std::string& input_file_name,
                        const std::string& clifford_file_name,
                        const std::string& output_file_name,
                        const std::string& resources_file_name,
                        int shots,
                        int paths_to_file,
                        bool dummy,
                        int greedy_order,
                        unsigned seed,
                        int num_threads,
                        bool use_h_gadget,
                  int rus_cap,
                  SvMode sv_mode,
                  const MsiResult* prebuilt, LiveBackend* backend,
                  const ExecConfig* exec_cfg_in) {
    const ExecConfig exec_cfg = exec_cfg_in ? *exec_cfg_in : ExecConfig::from_globals();
    if (backend && (num_threads != 1 || dummy || use_h_gadget ||
                    (sv_mode != SvMode::Auto && sv_mode != SvMode::Compressed)))
        throw std::invalid_argument("live backend requires one compressed MBQC worker");
    namespace fs = std::filesystem;
    const auto compile_start = std::chrono::steady_clock::now();

    // STEP 1: Build the MBQC pattern from the MSI circuit.
    // [review 2026-12-05, P1.2] gadgetized by the caller already, or here
    MsiResult msi_here;
    if (!prebuilt) {
        QuCirc qc(file_loc, input_file_name);
        qc.set_rus_cap(rus_cap);             // [M5]
        msi_here = qc.msi_circuit(file_loc, clifford_file_name, use_h_gadget);
    }
    const MsiResult& msi = prebuilt ? *prebuilt : msi_here;
    // [#2] statevector representation actually used
    const SvMode sv_eff = resolve_sv_mode(sv_mode, msi.n_rot > 0);
    if (!dummy && sv_eff == SvMode::Eager && msi.n_rot > 0)
        throw std::runtime_error("--sv-mode eager would hold all " +
                                 std::to_string(msi.t_count) +
                                 " magic qubits reserved by RUS ladders; use compressed or lazy");
    if (!dummy && sv_eff == SvMode::Eager && msi.t_count + 1 > COMPRESSED_MAX_LIVE)
        throw std::runtime_error("--sv-mode eager needs " + std::to_string(msi.t_count + 1) +
                                 " dense qubits, more than " + std::to_string(COMPRESSED_MAX_LIVE) +
                                 " (use compressed or --dummy)");
    MbqcPattern pattern = MbqcPattern::from_msi(msi);

    int q_count = pattern.q_count;
    int t_count = pattern.t_count;
    int cx_count = pattern.cx_count;
    int hs_count = pattern.hs_count;
    int nr_mmts  = pattern.nr_mmts;

    // Create output directory only when caller requested file outputs or provided a directory.
    const bool write_disk_outputs = !file_loc.empty() || !output_file_name.empty() ||
                                    !resources_file_name.empty() || paths_to_file > 0;
    std::string output_dir = file_loc + "output";
    if (write_disk_outputs) fs::create_directories(output_dir);

    // Pre-compute per-shot seeds for determinism regardless of thread count.
    std::vector<unsigned> shot_seeds(shots);
    if (seed == 0) {
        std::random_device rd;
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = rd();
    } else {
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = mix_shot_seed(seed, i);
    }

    // Dephased skeleton counts from the compiled circuit.
    const SkeletonCounts skel =
        (use_h_gadget || pattern.direct_sim_ops) ? SkeletonCounts{} : dephased_skeleton_counts(msi.circuit_list, q_count);

    // [compact tableau] Default Task-1 --mbqc engine: O((q_count + b_max)^2) rolling
    // inverse Clifford tableau with zero BitMatrix/nullspace/rem_x growth in t.
    // Legacy PbcStateMbqc path is kept for greedy_order >= 0, paths_to_file > 0, and
    // SvMode::Eager / Lazy.
    const bool use_compact = (greedy_order < 0) &&
                             (paths_to_file <= 0) &&
                             (dummy || sv_eff == SvMode::Compressed);
    if (pattern.direct_sim_ops && !use_compact) {
        throw std::invalid_argument(
            "direct rotations (--sim-direct-rz), mid-circuit reset, and stochastic Pauli noise "
            "require default CompactTableau execution (incompatible with --greedy-order, --paths, "
            "and --sv-mode eager/lazy)");
    }
    const bool sv_fp32 = exec_cfg.sv_fp32;
    if (sv_fp32 && !use_compact) {
        throw std::invalid_argument(
            "--sv-fp32 requires default CompactTableau compressed CPU execution "
            "(incompatible with --greedy-order, --paths, and --sv-mode eager/lazy)");
    }
    const int live_cap = backend ? std::min(LIVE_BACKEND_MAX_LIVE, backend->max_live_qubits())
                                 : (sv_fp32 ? 30 : COMPRESSED_MAX_LIVE);

    int live_probe = 0;
    int effective_batch_cap = 0;
    pbc_compact::CompactPatternMeta compact_meta;
    MbqcPrefix prefix_cache;
    const MbqcPrefix* prefix_ptr = nullptr;
    if (use_compact) {
        compact_meta = pbc_compact::CompactPatternMeta::build(pattern, true);
        pbc_compact::CompactShotConfig probe_cfg;
        probe_cfg.dummy = true;
        probe_cfg.backend = nullptr;
        probe_cfg.backend_limit = live_cap;
        probe_cfg.pivot_policy = exec_cfg.pivot_policy;
        probe_cfg.pivot_max_age = exec_cfg.pivot_max_age;
        probe_cfg.pivot_age_weight = exec_cfg.pivot_age_weight;
        probe_cfg.pivot_horizon = exec_cfg.pivot_horizon;
        probe_cfg.compute_stats = false;
        pbc_compact::CompactTableau probe_ws;
        live_probe = probe_ws.run_shot(compact_meta, probe_cfg,
                                       shot_seeds.empty() ? 1u : shot_seeds[0]).peak_live;
        if (exec_cfg.batch_readout != BatchReadoutMode::Off) {
            if (exec_cfg.batch_width_cap > 0) {
                effective_batch_cap = dummy ? exec_cfg.batch_width_cap
                                            : std::min(exec_cfg.batch_width_cap, live_cap);
            } else {
                const int seq_w = std::max(1, live_probe);
                effective_batch_cap = dummy ? seq_w : std::min(seq_w, live_cap);
            }
            probe_cfg.batch_readout = exec_cfg.batch_readout;
            probe_cfg.batch_width_cap = effective_batch_cap;
            live_probe = probe_ws.run_shot(compact_meta, probe_cfg,
                                           shot_seeds.empty() ? 1u : shot_seeds[0]).peak_live;
        }
    } else {
        const bool use_prefix_cache = !(pattern.rus_mode && pattern.t_count > 64 &&
                                        sv_eff != SvMode::Eager);
        prefix_cache = use_prefix_cache ? build_mbqc_prefix(pattern) : MbqcPrefix{};
        prefix_ptr = prefix_cache.valid ? &prefix_cache : nullptr;

        // Probe shot: dummy outcomes, own seed, before anything is allocated.
        live_probe = run_one_shot_mbqc(pattern, true, greedy_order,
                                       shot_seeds.empty() ? 1u : shot_seeds[0],
                                       shots, 0, sv_mode, nullptr, prefix_ptr, false).live_peak;
    }

    if (!dummy && sv_eff == SvMode::Compressed && live_probe > live_cap)
        throw std::runtime_error(
            std::string(backend ? "live backend: " : "statevector mode (compressed): ") +
            "the live magic register needs " + std::to_string(live_probe) +
            " qubits, more than " + std::to_string(live_cap) + " (use --dummy)");

    const auto compile_end = std::chrono::steady_clock::now();
    const double compile_time =
        std::chrono::duration<double>(compile_end - compile_start).count();
    auto wall_start = std::chrono::steady_clock::now();

    // Collect results from all shots.
    std::vector<ShotResult> shot_results(shots);

    int nthreads = std::max(1, std::min(num_threads, shots));
    const int sv_threads = (!backend && !dummy && num_threads > nthreads)
        ? std::max(1, num_threads / nthreads) : 1;

    if (use_compact) {
        pbc_compact::CompactShotConfig cfg;
        cfg.dummy = dummy;
        cfg.sv_fp32 = sv_fp32;
        cfg.backend = backend;
        cfg.backend_limit = live_cap;
        cfg.sv_threads = sv_threads;
        cfg.pivot_policy = exec_cfg.pivot_policy;
        cfg.pivot_max_age = exec_cfg.pivot_max_age;
        cfg.pivot_age_weight = exec_cfg.pivot_age_weight;
        cfg.pivot_horizon = exec_cfg.pivot_horizon;
        cfg.batch_readout = exec_cfg.batch_readout;
        cfg.batch_width_cap = effective_batch_cap;
        cfg.compute_stats = true;

        std::vector<pbc_compact::CompactTableau> c_workspaces(nthreads);
        run_in_blocks_indexed(shots, nthreads, [&](int tid, int shot) {
            auto r = c_workspaces[tid].run_shot(compact_meta, cfg, shot_seeds[shot]);
            shot_results[shot] = {
                std::move(r.outcome_str),
                r.compiled_depth,
                r.compiled_hs,
                r.compiled_cx,
                static_cast<double>(r.n_qm),
                r.sum_magic_weight,
                {},
                r.max_magic_weight,
                r.n_gadget_meas,
                r.rus_failures,
                r.sv_max_live,
                r.peak_live,
                r.n_ac_steps,
                r.n_dd_steps,
                r.n_qm,
                r.n_proc
            };
        });
    } else {
        std::vector<PbcStateMbqc> workspaces;
        workspaces.reserve(nthreads);
        for (int t = 0; t < nthreads; ++t) {
            workspaces.emplace_back(0);
            workspaces.back().comp.pivot_policy = exec_cfg.pivot_policy;
            workspaces.back().comp.pivot_max_age = exec_cfg.pivot_max_age;
            workspaces.back().comp.pivot_age_weight = exec_cfg.pivot_age_weight;
            workspaces.back().comp.pivot_horizon = exec_cfg.pivot_horizon;
            workspaces.back().comp.sv_threads = sv_threads;
        }
        if (backend) {
            workspaces.front().comp.backend = backend;
            workspaces.front().comp.backend_limit = live_cap;
        }

        // [review 2026-12-05, bug 7] One loop for both cases: run_in_blocks_indexed runs it inline for
        // one thread, else on the same static block partition as before; each worker reuses its workspace.
        run_in_blocks_indexed(shots, nthreads, [&](int tid, int shot) {
            shot_results[shot] = run_one_shot_mbqc(
                pattern, dummy, greedy_order, shot_seeds[shot],
                shot, paths_to_file, sv_mode, &workspaces[tid], prefix_ptr, true);
        });
    }

    auto wall_end = std::chrono::steady_clock::now();
    double total_time =
        std::chrono::duration<double>(wall_end - wall_start).count();

    // Merge results.
    std::map<std::string, int> results;
    double sum_compiled_depth = 0;
    double sum_compiled_hs = 0;
    double sum_compiled_cx = 0;
    double sum_num_measured = 0;
    double sum_magic_weight = 0;
    int max_magic_weight = 0;
    double sum_gadget_meas = 0;              // [M5]
    int rus_failures = 0;
    int rus_failed_shots = 0;
    std::map<int, int> measured_hist;
    int meas_ne_gadget = 0;
    int sv_max_live = 0;                     // [#2]
    int live_min = 0, live_max = 0, live_mismatch = 0;   // [C5]
    int skel_mismatch = 0;                                // [P5]
    const bool rus = msi.n_rus_qubits > 0;
    const std::string& b8_path = exec_cfg.out_b8_path;
    write_b8_shots(b8_path, shot_results, shots);

    for (int shot = 0; shot < shots; ++shot) {
        const auto& sr = shot_results[shot];
        if (b8_path.empty()) results[sr.outcome_str]++;
        sum_compiled_depth += sr.compiled_depth;
        sum_compiled_hs += sr.compiled_hs;
        sum_compiled_cx += sr.compiled_cx;
        sum_num_measured += sr.num_measured;
        sum_magic_weight += sr.sum_magic_weight;
        max_magic_weight = std::max(max_magic_weight, sr.max_magic_weight);
        sum_gadget_meas += sr.gadget_meas;
        rus_failures += sr.rus_failures;
        if (sr.rus_failures > 0) ++rus_failed_shots;
        measured_hist[static_cast<int>(sr.num_measured)]++;
        if (rus && static_cast<int>(sr.num_measured) != sr.gadget_meas) ++meas_ne_gadget;
        sv_max_live = std::max(sv_max_live, sr.sv_max_live);
        live_min = (shot == 0) ? sr.live_peak : std::min(live_min, sr.live_peak);   // [C5]
        live_max = std::max(live_max, sr.live_peak);
        if (!dummy && sv_eff == SvMode::Compressed && sr.live_peak != sr.sv_max_live)
            ++live_mismatch;
        if (skel.valid) {                                 // [P5] Proposition 5, this shot
            const int g = sr.gadget_meas, m = sr.n_proc - g;
            if (sr.n_ac != skel.A || sr.n_dd != skel.D || m != skel.m ||
                sr.n_q != g - skel.offset)
                ++skel_mismatch;
        }
    }

    double avg_compiled_depth = sum_compiled_depth / shots;
    double avg_compiled_hs = sum_compiled_hs / shots;
    double avg_compiled_cx = sum_compiled_cx / shots;
    double avg_num_measured = sum_num_measured / shots;
    double avg_magic_weight = (sum_num_measured > 0)
        ? sum_magic_weight / sum_num_measured : 0;
    int compiled_qubits = t_count + 1;

    // Write compilation-data output file.
    {
        std::ofstream comp_file(output_dir + "/" + output_file_name + ".txt");
        comp_file << "PBC MBQC compilation ("
                  << (dummy ? "dummy" : "statevector")
                  << " simulator, " << nthreads << " thread"
                  << (nthreads > 1 ? "s" : "") << ")\n";
        comp_file << "Total number of shots: " << shots << "\n";
        comp_file << "Number of shots recorded in this file: "
                  << paths_to_file << "\n\n";
        for (int shot = 0; shot < paths_to_file && shot < shots; ++shot)
            comp_file << shot_results[shot].path_info;
    }

    // Write resources file.
    {
        std::ofstream res(output_dir + "/" + resources_file_name + ".txt");
        res << "Resources of the original quantum circuit:\n\n";
        res << "Total number of qubits: " << q_count << "\n";
        if (msi.n_cs + msi.n_ccz + msi.n_rot + msi.n_rot_input > 0) {
            res << "Total number of T gates: " << msi.n_t << "\n";
            res << "Total number of CS gates: " << msi.n_cs << "\n";
            res << "Total number of CCZ gates: " << msi.n_ccz << "\n";
            if (msi.n_rot_input > 0) {           // [M5]
                res << "Total number of arbitrary-angle rotations: " << msi.n_rot;
                if (msi.n_rot != msi.n_rot_input)   // [2026-12-02] rotation merging
                    res << " (input: " << msi.n_rot_input
                        << "; the others merged or dropped by the T-count optimizer)";
                res << "\n";
                res << "Magic qubits reserved by RUS ladders: " << msi.n_rus_qubits << "\n";
            }
            res << "Total number of magic qubits: " << t_count << "\n";
        } else {
            res << "Total number of T gates: " << t_count << "\n";
        }
        res << "Total number of CNOT gates: " << cx_count << "\n";
        res << "Total number of H+S gates: " << hs_count << "\n";
        res << "Total number of Clifford gates: " << cx_count + hs_count << "\n\n";
        res << "----- Resources of the compiled computation (Scheme 1, MBQC): -----\n";
        res << "Total number of qubits: " << compiled_qubits << "\n";
        res << "Average actually measured Paulis: " << avg_num_measured << "\n";
        res << "Average depth: " << avg_compiled_depth << "\n";
        res << "Average single-qubit (H+S) gates: " << avg_compiled_hs << "\n";
        res << "Average CNOT gates: " << avg_compiled_cx << "\n";
        if (msi.n_rot > 0) {                     // [M5]
            res << "Average gadget measurements per shot: " << sum_gadget_meas / shots << "\n";
            res << "RUS failures (capped ladders, all shots): " << rus_failures << "\n";
        }
        // [#2] reported with rotations or an explicit --sv-mode; otherwise the
        // inherited resources file is unchanged
        // [C5] also in dummy mode: the size a statevector run would need
        if (rus || sv_mode != SvMode::Auto)
            res << "Live magic register of the compressed statevector (probe shot, "
                   "before the shots): " << live_probe << " qubits\n";
        if (skel.valid && (rus || sv_mode != SvMode::Auto))   // [P5]
            res << "Dephased skeleton (report Proposition 5): A = " << skel.A
                << " anti-commuting, D = " << skel.D << " dependent or deterministic "
                   "measurements per shot; quantum measurements r = g - " << skel.offset
                << " (q - m - s, s = " << skel.s << "); shots that differ: "
                << skel_mismatch << "\n";
        if (!dummy && sv_eff == SvMode::Compressed && (rus || sv_mode != SvMode::Auto))
            res << "Statevector: compressed magic register, largest live register "
                   "(all shots): " << sv_max_live << " qubits\n";
        res << "\n";
        res << "Total runtime: " << total_time << "s (" << shots << " shots, "
            << nthreads << " thread" << (nthreads > 1 ? "s" : "") << ")\n";
        res << "Classical runtime per shot: " << total_time / shots << "s\n";
    }

    // Write histogram JSON when disk outputs are enabled.
    if (write_disk_outputs) {
        std::string name = input_file_name;
        if (name.size() >= 5 && name.substr(name.size() - 5) == ".qasm")
            name = name.substr(0, name.size() - 5);
        std::ofstream histo(output_dir + "/Histogram_results-" + name + ".txt");
        histo << "{";
        bool first = true;
        for (const auto& [key, val] : results) {
            if (!first) histo << ", ";
            histo << "\"" << key << "\": " << val;
            first = false;
        }
        histo << "}";
    }

    PbcResult result;
    result.compile_time_s = compile_time;
    result.n_t = msi.n_t;
    result.n_cs = msi.n_cs;
    result.n_ccz = msi.n_ccz;
    result.n_rot = msi.n_rot;                // [M5]
    result.n_rot_input = msi.n_rot_input;    // [2026-12-02]
    result.rus_ladder_len = msi.rus_ladder_len;
    result.n_rus_qubits = msi.n_rus_qubits;
    result.avg_gadget_meas = sum_gadget_meas / shots;
    result.rus_failures = rus_failures;
    result.rus_failed_shots = rus_failed_shots;
    result.rus_cap_used = rus_cap;
    result.measured_hist = measured_hist;
    result.shots_meas_ne_gadget = meas_ne_gadget;
    result.sv_mode = sv_eff;                 // [#2]
    result.sv_max_live = sv_max_live;
    result.live_probe = live_probe;          // [C5]
    result.live_min = live_min;
    result.live_max = live_max;
    result.shots_live_mismatch = live_mismatch;
    result.skel = skel;                                   // [P5]
    result.shots_skel_mismatch = skel_mismatch;
    result.histogram      = results;
    result.shot_first_bit.reserve(shot_results.size());
    for (const auto& sr : shot_results) {
        result.shot_first_bit.push_back(sr.outcome_str.empty() ? 0 : (sr.outcome_str[0] == '1' ? 1 : 0));
    }
    result.q_count        = q_count;
    result.t_count        = t_count;
    result.cx_count       = cx_count;
    result.hs_count       = hs_count;
    result.nr_mmts        = nr_mmts;
    result.total_time_s   = total_time;
    result.compiled_depth = avg_compiled_depth;
    result.compiled_hs    = avg_compiled_hs;
    result.compiled_cx    = avg_compiled_cx;
    result.compiled_qubits = compiled_qubits;
    result.num_measured   = avg_num_measured;
    result.avg_magic_weight = avg_magic_weight;
    result.max_magic_weight = max_magic_weight;
    return result;
}

// ---------- hybrid_pbc ----------

// Per-sample input for hybrid PBC (pre-computed from master RNG).
struct HybridSampleInput {
    // [magic fork] one sampled decomposition term per virtual gadget, in the
    // sampling order `vorder` (was: a label string of T-state term digits).
    std::vector<int> choices;
    unsigned rng_seed;      // per-sample RNG seed
};

// Run one hybrid PBC sample and return the ξ value.
static double run_one_hybrid_sample(
        const std::vector<std::string>& clifford,
        int q_count, int t_count, int first_gate_index, int nr_mmts,
        const std::vector<MagicBlock>& magic_blocks,
        int greedy_order,
        const std::vector<MagicBlock>& vorder, double l1_norm,
        const HybridSampleInput& input) {

    // (b)+(c) [magic fork] Weight, signal and per-virtual-gadget preparation
    // gates (term `choices[s]` of the gadget's stabilizer decomposition).
    // For T-only input: same weights, same gate strings, same order as PBC_cpp_opt.
    double weight = 1.0;
    std::vector<std::vector<std::string>> unitary;
    for (size_t s = 0; s < vorder.size(); ++s) {
        const auto& b = vorder[s];
        int choice = input.choices.at(s);
        weight *= virtual_decomp(b.kind).weights.at(choice);
        unitary.push_back(virtual_prep_lines(b.kind, choice, b.first));
    }
    double signal = (weight >= 0) ? 1.0 : -1.0;

    // (d) Copy circuit and prepend unitary gates.
    auto clist = clifford;
    for (const auto& element : unitary) {
        for (int k = static_cast<int>(element.size()) - 1; k >= 0; --k) {
            clist.insert(clist.begin() + first_gate_index, element[k]);
        }
    }

    // (e) Initialize PBC state and run compilation loop.
    PbcState state;
    state.circuit_list = std::move(clist);
    state.q_count = q_count;
    state.t_count = t_count;
    state.first_gate_index = first_gate_index;
    state.dummy = false;
    state.greedy_order = greedy_order;
    state.magic_blocks = magic_blocks;
    state.rng.seed(input.rng_seed);

    auto [init_Paulis, init_outcomes] = initialize_lists(q_count, t_count);
    state.pipc_Paulis = init_Paulis;
    state.pipc_outcomes = init_outcomes;
    state.reduced_pipc_cache.clear();
    state.all_Paulis = init_Paulis;
    state.all_outcomes = init_outcomes;

    // [B3 fix, 2026-12-03] The output is the readout (classical target c_stab[0]: Task 2
    // has one readout, virtual gadgets write c_stab[1..]), not the LAST outcome: the T-count
    // optimizer can leave a gadget measurement after the readout (e.g. a T flushed at the end
    // of an unmeasured qubit), and the last outcome was then a gadget's coin (estimates
    // near 1/2; PBC_cpp_opt has the same bug, PBC_cpp does not).
    int out_idx = -1;
    for (int j = 0; j < nr_mmts; ++j) {
        MeasureInfo mi;
        PauliOperator current =
            find_new_Pauli(state.circuit_list, q_count, t_count, &mi);
        compiling(state, current);
        if (mi.cbit == "c_stab[0]") out_idx = static_cast<int>(state.all_outcomes.size()) - 1;
    }
    if (out_idx < 0) throw std::logic_error("hybrid sample: readout c_stab[0] not found");

    // (f) Compute outcome: signal * (-1)^(readout outcome) * l1_norm
    int last_outcome = state.all_outcomes.at(out_idx);
    return signal * std::pow(-1.0, last_outcome) * l1_norm;
}

HybridPbcResult hybrid_pbc_prebuilt(const std::string& file_loc,
                           const std::string& input_file_name,
                           const std::string& clifford_file_name,
                           const std::string& resources_file_name,
                           int greedy_order,
                           int virtual_qubits,
                           double precision,
                           double confidence_level,
                           unsigned seed,
                           int num_threads,
                           bool use_h_gadget,
                           int max_magic,
                           const MsiResult* prebuilt) {
    namespace fs = std::filesystem;
    static constexpr double SQRT2 = 1.4142135623730950488;

    // STEP 1: Gadgetize the input circuit with virtual qubits.
    // [review 2026-12-05, P1.2] gadgetized by the caller already, or here
    MsiResult msi_here;
    if (!prebuilt) {
        QuCircT2 qc(file_loc, input_file_name, virtual_qubits, max_magic);
        msi_here = qc.msi_circuit(file_loc, clifford_file_name, use_h_gadget);
    }
    const MsiResult& msi = prebuilt ? *prebuilt : msi_here;
    const auto& clifford = msi.circuit_list;
    int q_count_orig = msi.q_count;
    int t_count_orig = msi.t_count;
    int nr_mmts = msi.nr_mmts;
    // [magic fork] magic_blocks already describes the q_magic register only
    // (virtual gadgets live in q_stab), see QuCircT2::msi_circuit.
    const auto& magic_blocks = msi.magic_blocks;

    // Find first gate index.
    int first_gate_index = 0;
    for (int i = 0; i < static_cast<int>(clifford.size()); ++i) {
        if (starts_with(clifford[i], "h ") || starts_with(clifford[i], "s ") ||
            starts_with(clifford[i], "cx ")) {
            first_gate_index = i;
            break;
        }
    }

    // STEP 2: Adjust qubit counts for hybrid PBC.
    int t_count = t_count_orig - msi.n_virtual_qubits;
    int q_count = q_count_orig + msi.n_virtual_qubits;

    // STEP 3: Determine the required number of samples (Hoeffding's inequality).
    // [magic fork, M3] Virtual gadgets in sampling order: descending q_stab
    // position (for Clifford+T input = PBC_cpp_opt's order, s -> q_count-s-1).
    std::vector<MagicBlock> vorder = msi.virtual_blocks;
    std::sort(vorder.begin(), vorder.end(),
              [](const MagicBlock& a, const MagicBlock& b) { return a.first > b.first; });
    // l1 = sqrt2^(#T-type) * prod l1(others): same pow() arithmetic as PBC_cpp_opt for T.
    int n_tlike = 0;
    double l1_other = 1.0, l1sq_other = 1.0;
    for (const auto& b : vorder) {
        if (is_t_like(b.kind)) { ++n_tlike; continue; }
        l1_other   *= virtual_decomp(b.kind).l1;
        l1sq_other *= virtual_decomp(b.kind).l1_sq;
    }
    double l1_norm    = std::pow(SQRT2, n_tlike) * l1_other;
    double l1_squared = std::pow(2.0,   n_tlike) * l1sq_other;
    // [review 2026-12-05, bug 6] validated, and refused above HYBRID_MAX_SAMPLES (the cast of
    // a count above INT_MAX was undefined behaviour, e.g. 15 virtual T gadgets at eps = 0.005)
    const int nr_samples =
        static_cast<int>(hoeffding_samples(l1_squared, precision, confidence_level));

    // Create output directory.
    std::string output_dir = file_loc + "output";
    if (!file_loc.empty() || !resources_file_name.empty()) fs::create_directories(output_dir);

    // Pre-compute all sample inputs from master RNG (preserves determinism).
    std::mt19937 master_rng(seed == 0 ? std::random_device{}() : seed);
    std::vector<HybridSampleInput> sample_inputs(nr_samples);
    for (int sample = 0; sample < nr_samples; ++sample) {
        std::vector<int> choices;
        choices.reserve(vorder.size());
        for (const auto& b : vorder) {
            const auto& pr = virtual_decomp(b.kind).probs;
            std::discrete_distribution<int> dist(pr.begin(), pr.end());
            choices.push_back(dist(master_rng));
        }
        sample_inputs[sample] = {choices, static_cast<unsigned>(master_rng())};
    }

    auto wall_start = std::chrono::steady_clock::now();

    // Collect ξ values from all samples.
    std::vector<double> results(nr_samples);

    int nthreads = std::max(1, std::min(num_threads, nr_samples));

    // [review 2026-12-05, bug 7] One loop for both cases: run_in_blocks runs it inline for
    // one thread, else on the same static block partition as before; a worker's exception
    // is rethrown here after the join (it used to end the process in std::terminate).
    run_in_blocks(nr_samples, nthreads, [&](int sample) {
        results[sample] = run_one_hybrid_sample(
            clifford, q_count, t_count, first_gate_index, nr_mmts,
            magic_blocks, greedy_order,
            vorder, l1_norm, sample_inputs[sample]);
    });

    auto wall_end = std::chrono::steady_clock::now();
    double total_time = std::chrono::duration<double>(wall_end - wall_start).count();

    // Compute estimated probability.
    double rand_variable = 0.0;
    for (int i = 0; i < nr_samples; ++i)
        rand_variable += (1.0 - results[i]) / (2.0 * nr_samples);

    // Write results JSON.
    {
        std::ofstream out(output_dir + "/" + resources_file_name + "--results.txt");
        out << "[";
        for (int i = 0; i < static_cast<int>(results.size()); ++i) {
            if (i > 0) out << ", ";
            out << results[i];
        }
        out << "]";
    }

    // Write resources summary.
    {
        std::ofstream out(output_dir + "/" + resources_file_name + ".txt");
        out << "Chosen precision = " << precision << ". \n";
        out << "Chosen confidence level = " << confidence_level << ". \n";
        out << "------------------------------------------------\n";
        out << "The l1-norm = " << l1_norm << ". \n";
        out << "Total number of samples = " << nr_samples << ". \n";
        out << "The desired probability is p = " << rand_variable << ".\n";
        out << "------------------------------------------------\n";

        double avg_time = total_time / nr_samples;
        if (avg_time < 0.01)
            out << "Average time/sample = " << std::round(avg_time * 10000) / 10 << " ms. \n";
        else
            out << "Average time/sample = " << std::round(avg_time * 1000) / 1000 << " s. \n";

        if (total_time / 3600.0 < 1.0)
            out << "Total time = " << std::round(total_time / 60.0 * 1000) / 1000 << " minutes.";
        else
            out << "Total time = " << std::round(total_time / 3600.0 * 1000) / 1000 << " hours.";
    }

    return {results, rand_variable, nr_samples, l1_norm, total_time};
}

// ---------- hybrid_pbc_mbqc ----------

// Run one hybrid PBC sample using the MBQC tableau pipeline and return ξ.
// Per-sample cost: O(depth) to build MbqcPattern + O(nr_mmts × n) for the
// compilation loop — replaces O(nr_mmts × depth) find_new_Pauli string scans.
static double run_one_hybrid_sample_mbqc(
        const std::vector<std::string>& clifford,
        int q_count, int t_count, int first_gate_index, int nr_mmts,
        const std::vector<MagicBlock>& magic_blocks,
        int greedy_order,
        const std::vector<MagicBlock>& vorder, double l1_norm,
        const MbqcPattern& base,
        const HybridSampleInput& input) {

    // (b)+(c) [magic fork] Weight, signal and per-virtual-gadget preparation
    // gates (term `choices[s]` of the gadget's stabilizer decomposition).
    // For T-only input: same weights, same gate strings, same order as PBC_cpp_opt.
    double weight = 1.0;
    std::vector<std::vector<std::string>> unitary;
    for (size_t s = 0; s < vorder.size(); ++s) {
        const auto& b = vorder[s];
        int choice = input.choices.at(s);
        weight *= virtual_decomp(b.kind).weights.at(choice);
        unitary.push_back(virtual_prep_lines(b.kind, choice, b.first));
    }
    double signal = (weight >= 0) ? 1.0 : -1.0;

    // (d)+(e) [magic fork] The per-sample circuit is the base circuit with the
    // preparation gates inserted at first_gate_index, i.e. before every gate and
    // measurement; so the MbqcPattern (measurements + corrections) is the same for
    // all samples and is built ONCE by the caller (`base`).  The prep gates are
    // applied to the tableau first, in the order the insertion produced
    // (unitary[last] ... unitary[0], each in forward order) — the same tableau
    // operations as PBC_cpp_opt, without copying / re-parsing the circuit.
    (void)clifford; (void)first_gate_index; (void)nr_mmts;
    const MbqcPattern& pattern = base;

    // (f) Initialize MBQC state.
    int n = q_count + t_count;
    PbcStateMbqc state(n);
    state.q_count      = q_count;
    state.t_count      = t_count;
    state.dummy        = false;   // hybrid PBC always uses real statevector sim
    state.greedy_order = greedy_order;
    state.magic_blocks = magic_blocks;
    state.cbits.assign(pattern.num_cbits, -1);
    state.count_rule   = true;    // [item 1] Task 2 keeps the inherited rule
    state.record_all_paulis = false;  // [P3.1]
    state.rng.seed(input.rng_seed);

    auto [init_Paulis, init_outcomes] = initialize_lists(q_count, t_count);
    state.pipc_Paulis        = init_Paulis;
    state.pipc_outcomes      = init_outcomes;
    state.reduced_pipc_cache.clear();
    state.all_outcomes       = init_outcomes;

    // (g) Walk pre-parsed gates and measurements (zero per-shot string parsing,
    //     retiring measured rows after last_use).
    for (auto it = unitary.rbegin(); it != unitary.rend(); ++it)
        for (const auto& g : *it)
            state.tab.backward_apply_gate(g, q_count);
    int out_idx = -1;                          // [B3 fix] readout = c_stab[0] (see string pipeline)
    const int n_gates = static_cast<int>(pattern.gates.size());
    const int n_meas  = static_cast<int>(pattern.measurements.size());
    const bool has_last_use = static_cast<int>(pattern.last_use.size()) == n;
    int gk = 0, mk = 0;
    while (gk < n_gates || mk < n_meas) {
        if (gk < n_gates && (mk >= n_meas || pattern.gates[gk].circuit_pos < pattern.measurements[mk].circuit_pos)) {
            const auto& g = pattern.gates[gk++];
            switch (g.op) {
                case 'h': state.tab.backward_h(g.a); break;
                case 's': state.tab.backward_s(g.a); break;
                case 'd': state.tab.backward_sdg(g.a); break;
                case 'c': state.tab.backward_cx(g.a, g.b); break;
            }
        } else {
            const auto& m = pattern.measurements[mk++];
            compiling_mbqc(state, m);
            if (has_last_use && m.circuit_pos >= pattern.last_use[m.qubit_idx])
                state.tab.retire_qubit(m.qubit_idx);
            if (pattern.circuit_list[m.circuit_pos].find("-> c_stab[0];") != std::string::npos)
                out_idx = static_cast<int>(state.all_outcomes.size()) - 1;
        }
    }
    if (out_idx < 0) throw std::logic_error("hybrid sample (MBQC): readout c_stab[0] not found");

    // (h) Compute ξ = signal × (−1)^readout outcome × l1_norm.
    int    last_outcome = state.all_outcomes.at(out_idx);
    return signal * std::pow(-1.0, last_outcome) * l1_norm;
}

HybridPbcResult hybrid_pbc_mbqc_prebuilt(const std::string& file_loc,
                                const std::string& input_file_name,
                                const std::string& clifford_file_name,
                                const std::string& resources_file_name,
                                int greedy_order,
                                int virtual_qubits,
                                double precision,
                                double confidence_level,
                                unsigned seed,
                                int num_threads,
                                bool use_h_gadget,
                           int max_magic,
                           const MsiResult* prebuilt) {
    namespace fs = std::filesystem;
    static constexpr double SQRT2 = 1.4142135623730950488;

    // STEP 1: Gadgetize the input circuit with virtual qubits (same as hybrid_pbc).
    // [review 2026-12-05, P1.2] gadgetized by the caller already, or here
    MsiResult msi_here;
    if (!prebuilt) {
        QuCircT2 qc(file_loc, input_file_name, virtual_qubits, max_magic);
        msi_here = qc.msi_circuit(file_loc, clifford_file_name, use_h_gadget);
    }
    const MsiResult& msi = prebuilt ? *prebuilt : msi_here;
    const auto& clifford = msi.circuit_list;
    int q_count_orig = msi.q_count;
    int t_count_orig = msi.t_count;
    int nr_mmts = msi.nr_mmts;

    // [magic fork] magic_blocks already describes the q_magic register only
    // (virtual gadgets live in q_stab), see QuCircT2::msi_circuit.
    const auto& magic_blocks = msi.magic_blocks;

    // Find first gate index (same logic as hybrid_pbc).
    int first_gate_index = 0;
    for (int i = 0; i < static_cast<int>(clifford.size()); ++i) {
        if (starts_with(clifford[i], "h ") || starts_with(clifford[i], "s ") ||
            starts_with(clifford[i], "cx ")) {
            first_gate_index = i;
            break;
        }
    }

    // STEP 2: Hybrid-adjusted qubit counts.
    // q_count includes the virtual stab qubits; t_count excludes them.
    int t_count = t_count_orig - msi.n_virtual_qubits;
    int q_count = q_count_orig + msi.n_virtual_qubits;

    // [magic fork] Build the MbqcPattern once (identical for every sample; see
    // run_one_hybrid_sample_mbqc).  Hybrid-adjusted counts: q_stab[i] -> row i,
    // q_magic[j] -> row q_count + j.
    MsiResult base_stub;
    base_stub.circuit_list = clifford;
    base_stub.q_count      = q_count;
    base_stub.t_count      = t_count;
    base_stub.nr_mmts      = nr_mmts;
    base_stub.magic_blocks = magic_blocks;
    base_stub.cx_count     = 0;
    base_stub.hs_count     = 0;
    const MbqcPattern base_pattern = MbqcPattern::from_msi(base_stub);

    // STEP 3: Hoeffding sample count (identical to hybrid_pbc).
    // [magic fork, M3] Virtual gadgets in sampling order: descending q_stab
    // position (for Clifford+T input = PBC_cpp_opt's order, s -> q_count-s-1).
    std::vector<MagicBlock> vorder = msi.virtual_blocks;
    std::sort(vorder.begin(), vorder.end(),
              [](const MagicBlock& a, const MagicBlock& b) { return a.first > b.first; });
    // l1 = sqrt2^(#T-type) * prod l1(others): same pow() arithmetic as PBC_cpp_opt for T.
    int n_tlike = 0;
    double l1_other = 1.0, l1sq_other = 1.0;
    for (const auto& b : vorder) {
        if (is_t_like(b.kind)) { ++n_tlike; continue; }
        l1_other   *= virtual_decomp(b.kind).l1;
        l1sq_other *= virtual_decomp(b.kind).l1_sq;
    }
    double l1_norm    = std::pow(SQRT2, n_tlike) * l1_other;
    double l1_squared = std::pow(2.0,   n_tlike) * l1sq_other;
    // [review 2026-12-05, bug 6] validated, and refused above HYBRID_MAX_SAMPLES (the cast of
    // a count above INT_MAX was undefined behaviour, e.g. 15 virtual T gadgets at eps = 0.005)
    const int nr_samples =
        static_cast<int>(hoeffding_samples(l1_squared, precision, confidence_level));

    // Create output directory.
    std::string output_dir = file_loc + "output";
    if (!file_loc.empty() || !resources_file_name.empty()) fs::create_directories(output_dir);

    // Pre-compute all sample inputs from master RNG (preserves determinism).
    std::mt19937 master_rng(seed == 0 ? std::random_device{}() : seed);
    std::vector<HybridSampleInput> sample_inputs(nr_samples);
    for (int sample = 0; sample < nr_samples; ++sample) {
        std::vector<int> choices;
        choices.reserve(vorder.size());
        for (const auto& b : vorder) {
            const auto& pr = virtual_decomp(b.kind).probs;
            std::discrete_distribution<int> dist(pr.begin(), pr.end());
            choices.push_back(dist(master_rng));
        }
        sample_inputs[sample] = {choices, static_cast<unsigned>(master_rng())};
    }

    auto wall_start = std::chrono::steady_clock::now();

    // Collect ξ values from all samples (MBQC variant).
    std::vector<double> results(nr_samples);

    int nthreads = std::max(1, std::min(num_threads, nr_samples));

    // [review 2026-12-05, bug 7] One loop for both cases: run_in_blocks runs it inline for
    // one thread, else on the same static block partition as before; a worker's exception
    // is rethrown here after the join (it used to end the process in std::terminate).
    run_in_blocks(nr_samples, nthreads, [&](int sample) {
        results[sample] = run_one_hybrid_sample_mbqc(
            clifford, q_count, t_count, first_gate_index, nr_mmts,
            magic_blocks, greedy_order,
            vorder, l1_norm, base_pattern, sample_inputs[sample]);
    });

    auto wall_end = std::chrono::steady_clock::now();
    double total_time = std::chrono::duration<double>(wall_end - wall_start).count();

    // Compute estimated probability (same formula as hybrid_pbc).
    double rand_variable = 0.0;
    for (int i = 0; i < nr_samples; ++i)
        rand_variable += (1.0 - results[i]) / (2.0 * nr_samples);

    // Write results JSON.
    {
        std::ofstream out(output_dir + "/" + resources_file_name + "--results.txt");
        out << "[";
        for (int i = 0; i < static_cast<int>(results.size()); ++i) {
            if (i > 0) out << ", ";
            out << results[i];
        }
        out << "]";
    }

    // Write resources summary.
    {
        std::ofstream out(output_dir + "/" + resources_file_name + ".txt");
        out << "Chosen precision = " << precision << ". \n";
        out << "Chosen confidence level = " << confidence_level << ". \n";
        out << "------------------------------------------------\n";
        out << "The l1-norm = " << l1_norm << ". \n";
        out << "Total number of samples = " << nr_samples << ". \n";
        out << "The desired probability is p = " << rand_variable << ".\n";
        out << "------------------------------------------------\n";

        double avg_time = total_time / nr_samples;
        if (avg_time < 0.01)
            out << "Average time/sample = " << std::round(avg_time * 10000) / 10 << " ms. \n";
        else
            out << "Average time/sample = " << std::round(avg_time * 1000) / 1000 << " s. \n";

        if (total_time / 3600.0 < 1.0)
            out << "Total time = " << std::round(total_time / 60.0 * 1000) / 1000 << " minutes.";
        else
            out << "Total time = " << std::round(total_time / 3600.0 * 1000) / 1000 << " hours.";
    }

    return {results, rand_variable, nr_samples, l1_norm, total_time};
}

// ---------- [cap, 2026-12-04] single shot of a compiled circuit (Task-2 --cap driver) ----------

SingleShot run_single_shot(const MsiResult& msi, bool dummy, int greedy_order, unsigned seed,
                           SvMode sv_mode) {
    const auto& clifford = msi.circuit_list;
    int first_gate_index = 0;                 // as in run_pbc
    for (int i = 0; i < static_cast<int>(clifford.size()); ++i) {
        if (starts_with(clifford[i], "h ") || starts_with(clifford[i], "s ") ||
            starts_with(clifford[i], "cx ")) {
            first_gate_index = i;
            break;
        }
    }
    const ShotResult r = run_one_shot(clifford, msi.q_count, msi.t_count, first_gate_index,
                                      msi.magic_blocks, dummy, greedy_order, seed, 0, 0, sv_mode);
    return {r.outcome_str, r.live_peak, r.rus_failures};
}

SingleShot run_single_shot_mbqc(const MbqcPattern& pattern, bool dummy, int greedy_order,
                                unsigned seed, SvMode sv_mode) {
    const ShotResult r = run_one_shot_mbqc(pattern, dummy, greedy_order, seed, 0, 0, sv_mode,
                                           nullptr, nullptr, false);
    return {r.outcome_str, r.live_peak, r.rus_failures};
}

SingleShot run_single_shot_mbqc_fast(const MbqcPattern& pattern, const MbqcPrefix* prefix,
                                     PbcStateMbqc& ws, bool dummy, int greedy_order,
                                     unsigned seed, SvMode sv_mode) {
    const ShotResult r = run_one_shot_mbqc(pattern, dummy, greedy_order, seed, 0, 0, sv_mode,
                                           &ws, prefix, false);
    return {r.outcome_str, r.live_peak, r.rus_failures};
}

// ---------- [review 2026-12-05, P1.2] the drivers with their original signatures ----------
// Each compiles the circuit itself (prebuilt = nullptr) and is otherwise the *_prebuilt function.
PbcResult run_pbc(const std::string& file_loc, const std::string& input_file_name,
                  const std::string& clifford_file_name, const std::string& output_file_name,
                  const std::string& resources_file_name, int shots, int paths_to_file, bool dummy,
                  int greedy_order, unsigned seed, int num_threads, bool use_h_gadget, int rus_cap,
                  SvMode sv_mode) {
    return run_pbc_prebuilt(file_loc, input_file_name, clifford_file_name, output_file_name,
                            resources_file_name, shots, paths_to_file, dummy, greedy_order, seed,
                            num_threads, use_h_gadget, rus_cap, sv_mode, nullptr);
}
PbcResult run_pbc_mbqc(const std::string& file_loc, const std::string& input_file_name,
                       const std::string& clifford_file_name, const std::string& output_file_name,
                       const std::string& resources_file_name, int shots, int paths_to_file, bool dummy,
                       int greedy_order, unsigned seed, int num_threads, bool use_h_gadget,
                       int rus_cap, SvMode sv_mode) {
    return run_pbc_mbqc_prebuilt(file_loc, input_file_name, clifford_file_name, output_file_name,
                                 resources_file_name, shots, paths_to_file, dummy, greedy_order, seed,
                                 num_threads, use_h_gadget, rus_cap, sv_mode, nullptr);
}
PbcResult run_pbc_1wqc(const std::string& file_loc, const std::string& input_file_name,
                       const std::string& clifford_file_name, const std::string& output_file_name,
                       const std::string& resources_file_name, ProcessingOrder order, int shots,
                       int paths_to_file, bool dummy, int greedy_order, unsigned seed, int num_threads,
                       bool use_h_gadget) {
    return run_pbc_1wqc_prebuilt(file_loc, input_file_name, clifford_file_name, output_file_name,
                                 resources_file_name, order, shots, paths_to_file, dummy, greedy_order,
                                 seed, num_threads, use_h_gadget, nullptr);
}
HybridPbcResult hybrid_pbc(const std::string& file_loc, const std::string& input_file_name,
                           const std::string& clifford_file_name,
                           const std::string& resources_file_name, int greedy_order, int virtual_qubits,
                           double precision, double confidence_level, unsigned seed, int num_threads,
                           bool use_h_gadget, int max_magic) {
    return hybrid_pbc_prebuilt(file_loc, input_file_name, clifford_file_name, resources_file_name,
                               greedy_order, virtual_qubits, precision, confidence_level, seed,
                               num_threads, use_h_gadget, max_magic, nullptr);
}
HybridPbcResult hybrid_pbc_mbqc(const std::string& file_loc, const std::string& input_file_name,
                                const std::string& clifford_file_name,
                                const std::string& resources_file_name, int greedy_order,
                                int virtual_qubits, double precision, double confidence_level,
                                unsigned seed, int num_threads, bool use_h_gadget, int max_magic) {
    return hybrid_pbc_mbqc_prebuilt(file_loc, input_file_name, clifford_file_name, resources_file_name,
                                    greedy_order, virtual_qubits, precision, confidence_level, seed,
                                    num_threads, use_h_gadget, max_magic, nullptr);
}
