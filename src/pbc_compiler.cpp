// pbc_compiler.cpp — PBC compilation loop, greedy optimizer, dummy simulator.
// Originally a faithful port of c_and_c.py (F.C.R. Peres): find_new_Pauli,
// greedy, compiling, qu_computing (dummy), run_pbc.
// [OPT FORK] Forked from ../PBC_cpp/ for algorithmic experimentation.

#include "pbc_compiler.h"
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

// [bug 7] See pbc_compiler.h.
void run_in_blocks(int total, int num_threads, const std::function<void(int)>& item) {
    const int nthreads = std::max(1, std::min(num_threads, total));
    if (nthreads <= 1) {
        for (int i = 0; i < total; ++i) item(i);
        return;
    }
    std::exception_ptr first_err;
    std::mutex err_mtx;
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    auto join_all = [&]() { for (auto& th : threads) if (th.joinable()) th.join(); };

    const int per_thread = total / nthreads;
    const int remainder = total % nthreads;
    int start = 0;
    try {
        for (int t = 0; t < nthreads; ++t) {
            const int end = start + per_thread + (t < remainder ? 1 : 0);
            threads.emplace_back([&, start, end]() {
                try {
                    for (int i = start; i < end && !stop.load(std::memory_order_relaxed); ++i)
                        item(i);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!first_err) first_err = std::current_exception();
                    stop.store(true, std::memory_order_relaxed);
                }
            });
            start = end;
        }
    } catch (...) {                       // a thread could not be started
        stop.store(true, std::memory_order_relaxed);
        join_all();
        throw;
    }
    join_all();
    if (first_err) std::rethrow_exception(first_err);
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
            int i = std::stoi(line.substr(lb + 1, rb - lb - 1));

            // register name between "measure " and "["
            auto sp = line.find(' ');
            std::string reg = line.substr(sp + 1, lb - sp - 1);

            if (reg == "q_stab") {
                bin_vec[i + total] = 1;  // Z on stabilizer qubit i
            } else if (reg == "q_magic") {
                bin_vec[i + 2 * q_count + t_count] = 1;  // Z on magic qubit i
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
    }
    // [P2.1] Sync any blocks appended dynamically (compact RUS rung pool).
    for (const auto& b : blocks) {
        if (b.first < t_count && block_size[b.first] != b.size) {
            for (int u = 0; u < b.size; ++u) {
                block_of.at(b.first + u) = b.first;
                block_size.at(b.first + u) = b.size;
            }
        }
    }
    for (int j = 0; j < t_count; ++j) {
        if (!(bv[q_count + j] || bv[n + q_count + j])) continue;
        const int b = block_of[j];
        if (!active[b]) { active[b] = 1; activated += block_size[j]; }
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

namespace {
// i^phase X^x Z^z over slots (X before Z on each slot; Hermitian Y = i X Z).
struct SlotPauli {
    std::vector<uint8_t> x, z;
    int phase = 0;
};

// P -> g P g^dagger.
void conjugate(SlotPauli& p, const CompressedMagicState::Gate& g) {
    switch (g.op) {
        case 'h':                                   // X <-> Z, XZ -> ZX = -XZ
            p.phase += 2 * (p.x[g.a] & p.z[g.a]);
            std::swap(p.x[g.a], p.z[g.a]);
            break;
        case 's':                                   // X -> iXZ, Z -> Z
            p.phase += p.x[g.a];
            p.z[g.a] ^= p.x[g.a];
            break;
        case 'c':                                   // X_a -> X_a X_b, Z_b -> Z_a Z_b
            p.x[g.b] ^= p.x[g.a];
            p.z[g.a] ^= p.z[g.b];
            break;
        default:
            throw std::logic_error("compressed statevector: bad frame gate");
    }
    p.phase &= 3;
}
}  // namespace

QuComputingResult qu_computing_compressed(int q_count, int t_count,
                                          const PauliOperator& current_Pauli,
                                          CompressedMagicState& st,
                                          const std::vector<MagicBlock>& blocks,
                                          std::mt19937& rng) {
    const int n = q_count + t_count;
    const auto& bv = current_Pauli.bin_vec;
    if (static_cast<int>(st.slot.size()) != t_count) {
        st.slot.assign(t_count, -1);
        st.block_of.assign(t_count, -1);
    }
    // [P2.1] Sync any newly added dynamic RUS blocks into st.block_of.
    for (int b = static_cast<int>(blocks.size()) - 1; b >= 0; --b) {
        if (st.block_of.at(blocks[b].first) == b) break;
        for (int u = 0; u < blocks[b].size; ++u)
            st.block_of.at(blocks[b].first + u) = b;
    }
    if (st.amps.empty()) { st.amps.assign(1, {1.0, 0.0}); st.n_live = 0; }

    // 1. Activate the blocks this Pauli touches: tensor factor in its resource state,
    //    new slots on the highest bits.  [C5, 2026-12-02] The cap is checked for all
    //    new blocks together, before anything is allocated (as in PBC_cpp_opt).
    {
        int n_new = 0;
        std::vector<char> counted(blocks.size(), 0);
        for (int j = 0; j < t_count; ++j) {
            if (!(bv[q_count + j] || bv[n + q_count + j]) || st.slot[j] >= 0) continue;
            const int bi = st.block_of[j];
            if (bi < 0)
                throw std::logic_error("qu_computing_compressed: magic qubit outside every block");
            if (!counted[bi]) { counted[bi] = 1; n_new += blocks[bi].size; }
        }
        if (st.n_live + n_new > COMPRESSED_MAX_LIVE)
            throw std::runtime_error("statevector mode (compressed): more than " +
                                     std::to_string(COMPRESSED_MAX_LIVE) +
                                     " live magic qubits in one shot (use --dummy)");
    }
    for (int j = 0; j < t_count; ++j) {
        bool touched = bv[q_count + j] || bv[n + q_count + j];
        if (!touched || st.slot[j] >= 0) continue;
        const int bi = st.block_of[j];
        if (bi < 0)
            throw std::logic_error("qu_computing_compressed: magic qubit outside every block");
        const MagicBlock& blk = blocks[bi];
        Statevector bs(blk.size);
        MagicBlock local = blk;
        local.first = 0;
        prepare_magic_block(bs, local);
        const size_t old_dim = st.amps.size();
        std::vector<Statevector::Complex> next(old_dim * bs.amps.size());
        for (size_t b = 0; b < bs.amps.size(); ++b)
            for (size_t i = 0; i < old_dim; ++i)
                next[i + b * old_dim] = st.amps[i] * bs.amps[b];
        st.amps = std::move(next);
        for (int u = 0; u < blk.size; ++u) {
            st.slot[blk.first + u] = static_cast<int>(st.pos.size());
            st.pos.push_back(st.n_live + u);
            st.value.push_back(-1);
        }
        st.n_live += blk.size;
    }
    st.max_live = std::max(st.max_live, st.n_live);

    // 2. The unsigned magic part of the Pauli, in slots, moved through the frame.
    const int ns = static_cast<int>(st.pos.size());
    SlotPauli sp;
    sp.x.assign(ns, 0);
    sp.z.assign(ns, 0);
    for (int j = 0; j < t_count; ++j) {
        const uint8_t x = bv[q_count + j], z = bv[n + q_count + j];
        if (!x && !z) continue;
        const int s = st.slot[j];
        sp.x[s] = x;
        sp.z[s] = z;
        sp.phase += x & z;                          // Y = i X Z
    }
    sp.phase &= 3;
    for (const auto& g : st.frame) conjugate(sp, g);

    // 3. Removed slots carry a known Z value; an X there would mean that this Pauli
    //    anti-commutes with an earlier quantum measurement.
    for (int s = 0; s < ns; ++s) {
        if (st.pos[s] >= 0) continue;
        if (sp.x[s])
            throw std::logic_error("qu_computing_compressed: Pauli anti-commutes with an "
                                   "earlier quantum measurement");
        if (sp.z[s]) {
            sp.phase += 2 * st.value[s];
            sp.z[s] = 0;
        }
    }
    sp.phase &= 3;

    // 4. Reduce the live part to i^phase Z_pivot with h, s, cx (applied to the state,
    //    the Pauli and the frame), then measure and remove the pivot.
    std::vector<int> support;
    for (int s = 0; s < ns; ++s)
        if (st.pos[s] >= 0 && (sp.x[s] || sp.z[s])) support.push_back(s);

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    // Eager's sv.reset of its auxiliary qubit draws one number before every quantum
    // measurement after the first (t > 1); reproduced so that the outcomes coincide.
    if (st.eager_rng && st.n_meas > 0 && t_count > 1) (void)dist(rng);
    ++st.n_meas;
    int raw;
    if (support.empty()) {
        // +-identity on the live register: the outcome is already fixed.
        if (sp.phase & 1)
            throw std::logic_error("qu_computing_compressed: non-Hermitian Pauli");
        const double p0 = (sp.phase == 0) ? 1.0 : 0.0;
        raw = (dist(rng) < p0) ? 0 : 1;            // same RNG use as the other modes
    } else {
        Statevector sv(std::move(st.amps));
        auto apply = [&](char op, int a, int b) {
            const CompressedMagicState::Gate g{op, a, b};
            conjugate(sp, g);
            st.frame.push_back(g);
            if (op == 'h') sv.h(st.pos[a]);
            else if (op == 's') sv.s(st.pos[a]);
            else sv.cx(st.pos[a], st.pos[b]);
        };
        for (int s : support) {
            if (sp.x[s] && sp.z[s]) apply('s', s, -1);   // Y -> -X
            if (sp.x[s]) apply('h', s, -1);              // X -> Z
        }
        const int pivot = support.back();
        for (int s : support)
            if (s != pivot) apply('c', s, pivot);        // Z_s Z_p -> Z_p
        if (sp.phase & 1)
            throw std::logic_error("qu_computing_compressed: non-Hermitian Pauli");

        const int k = st.pos[pivot];
        const double pk0 = sv.prob0(k);
        const double p0 = (sp.phase == 0) ? pk0 : 1.0 - pk0;   // P(Pauli = +1)
        raw = (dist(rng) < p0) ? 0 : 1;
        const int bit = raw ^ (sp.phase == 2 ? 1 : 0);
        const double prob = (raw == 0) ? p0 : 1.0 - p0;

        const size_t half = sv.amps.size() / 2;
        const size_t low = (size_t(1) << k) - 1;
        const double inv = 1.0 / std::sqrt(prob);
        std::vector<Statevector::Complex> out(half);
        for (size_t i = 0; i < half; ++i)
            out[i] = sv.amps[((i & ~low) << 1) | (size_t(bit) << k) | (i & low)] * inv;
        st.amps = std::move(out);
        st.pos[pivot] = -1;
        st.value[pivot] = static_cast<int8_t>(bit);
        for (int s = 0; s < ns; ++s)
            if (st.pos[s] > k) --st.pos[s];
        --st.n_live;
    }

    int outcome = raw;
    if (bv.back() == 1) outcome ^= 1;
    return {outcome, 0};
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
    const int n_pipc_magic = static_cast<int>(state.pipc_Paulis.size()) - q_count;
    if (state.packed_wm != wm || static_cast<int>(state.packed_pipc_sign.size()) != n_pipc_magic) {
        sync_packed_pipc(state);
    }
    if (static_cast<int>(state.scratch_mx.size()) < wm) {
        state.scratch_mx.resize(wm);
        state.scratch_mz.resize(wm);
    }

    int outcome = 0;

    // 1. Fast packed commutation check against Z_0..Z_{q-1} and packed pipc_Paulis[q..].
    int index_ac = state.tab.first_stab_x_bit(row_idx, q_count);
    uint8_t cur_sign = 0;
    if (index_ac == -1) {
        state.tab.extract_magic_packed(row_idx, q_count, t_count,
                                       state.scratch_mx.data(), state.scratch_mz.data(), cur_sign);
        const uint64_t* mx = state.scratch_mx.data();
        const uint64_t* mz = state.scratch_mz.data();
        for (int k = 0; k < n_pipc_magic; ++k) {
            const uint64_t* px = &state.packed_pipc_x[static_cast<size_t>(k) * wm];
            const uint64_t* pz = &state.packed_pipc_z[static_cast<size_t>(k) * wm];
            uint64_t acc = 0;
            for (int w = 0; w < wm; ++w) acc ^= (mx[w] & pz[w]) ^ (mz[w] & px[w]);
            if (__builtin_popcountll(acc) & 1) {
                index_ac = q_count + k;
                break;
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

        // Apply V-gate correction directly in packed words using row_idx as Q!
        if (index_ac < q_count) {
            state.tab.backward_v_with_row(index_ac, nullptr, row_idx, sP, sQ);
        } else {
            state.tab.backward_v_with_row(-1, &state.pipc_Paulis[index_ac], row_idx, sP, sQ);
        }

        if (state.ac_stats) state.ac_stats->record(AcStats::Cls::AntiCommute, meas.num_if_lines > 0);
        ++state.n_ac_steps;                                  // [P5]

    } else {
        // Commutes with all PIPC Paulis.  Check triviality in packed magic words.
        bool trivial = true;
        for (int w = 0; w < wm; ++w) {
            if (state.scratch_mx[w] | state.scratch_mz[w]) { trivial = false; break; }
        }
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
            std::vector<int> kernel;
            if (n_pipc_magic == 0) {
                if (state.matrix.total_cols_ == 0) state.matrix = BitMatrix(total_cols);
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
                kernel = nullspace(state.matrix);
            }

            if (!kernel.empty()) {
                // Dependent: compute product sign directly in packed magic words!
                std::vector<uint64_t> prod_x(wm, 0), prod_z(wm, 0);
                uint8_t prod_s = 0;
                outcome = 0;
                const int nr_rows = static_cast<int>(kernel.size());
                for (int i = 0; i < nr_rows - 1; ++i) {
                    if (kernel[i] == 1) {
                        outcome = (outcome + state.pipc_outcomes[i + q_count]) & 1;
                        const uint64_t* px = &state.packed_pipc_x[static_cast<size_t>(i) * wm];
                        const uint64_t* pz = &state.packed_pipc_z[static_cast<size_t>(i) * wm];
                        int gs = packed_g_sum(prod_x.data(), prod_z.data(), px, pz, wm);
                        gs = ((gs + 2 * prod_s + 2 * state.packed_pipc_sign[i]) % 4 + 4) % 4;
                        for (int w = 0; w < wm; ++w) {
                            prod_x[w] ^= px[w];
                            prod_z[w] ^= pz[w];
                        }
                        prod_s = (gs == 2) ? 1 : 0;
                    }
                }
                outcome = (outcome + prod_s + cur_sign) & 1;
                if (state.record_all_paulis) {
                    state.all_Paulis.push_back(state.tab.extract_z_pauli(meas.qubit_idx));
                }
                if (state.ac_stats) state.ac_stats->record(AcStats::Cls::Dependent, meas.num_if_lines > 0);
                ++state.n_dd_steps;                          // [P5]
            } else {
                // Independent: needs quantum measurement.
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
                        if (matrix_backup.total_cols_ == 0) matrix_backup = BitMatrix(total_cols);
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
                        nullspace(matrix_backup);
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
                    auto qr = measure_magic(state.sv_mode, state.rus_mode, q_count, t_count,
                                            current_Pauli, state.state_vector, state.lazy,
                                            state.comp, state.magic_blocks, state.rng);   // [#2]
                    outcome = qr.outcome;
                }

                state.first_qm = true;
                if (state.record_all_paulis) state.all_Paulis.push_back(current_Pauli);
                state.pipc_Paulis.push_back(std::move(current_Pauli));
                state.pipc_outcomes.push_back(outcome);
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
    }
    for (const auto& c : meas.corrections) {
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

// ---------- run_one_shot_mbqc ----------

static ShotResult run_one_shot_mbqc_impl(
        const MbqcPattern& pattern,
        bool dummy, int greedy_order, unsigned shot_seed,
        int shot_index, int paths_to_file, SvMode sv_mode,
        bool use_compact_rus) {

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

    PbcStateMbqc state(n);
    state.q_count      = q_count;
    state.t_count      = t_local;
    state.dummy        = dummy;
    state.greedy_order = greedy_order;
    if (!use_compact_rus) {
        state.tdg_indices  = pattern.tdg_indices;
        state.magic_blocks = pattern.magic_blocks;
    } else {
        state.magic_blocks.reserve(t_local);
    }
    state.cbits.assign(pattern.num_cbits, -1);
    state.rus_mode = pattern.rus_mode;                       // [M5]
    state.sv_mode = sv_mode;                                 // [#2]
    state.record_all_paulis = (shot_index < paths_to_file);  // [P3.1]
    state.rng.seed(shot_seed);

    auto [init_Paulis, init_outcomes] = initialize_lists(q_count, t_local);
    state.pipc_Paulis = init_Paulis;
    state.pipc_outcomes = init_outcomes;
    state.reduced_pipc_cache.clear();
    if (state.record_all_paulis) state.all_Paulis = init_Paulis;
    state.all_outcomes = init_outcomes;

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
                break;
            }
        }
    };

    // [P2.1] Walk pre-parsed gates and measurements in circuit_pos order (zero per-shot
    // string parsing), retiring measured qubits once their last_use has passed.
    const int n_gates = static_cast<int>(pattern.gates.size());
    const int n_meas  = static_cast<int>(pattern.measurements.size());
    const bool has_last_use = static_cast<int>(pattern.last_use.size()) == q_count + full_t;
    int gk = 0, mk = 0;
    while (gk < n_gates || mk < n_meas) {
        if (gk < n_gates && (mk >= n_meas || pattern.gates[gk].circuit_pos < pattern.measurements[mk].circuit_pos)) {
            apply_gate(pattern.gates[gk++]);
            if (overflow) return run_one_shot_mbqc_impl(pattern, dummy, greedy_order, shot_seed,
                                                        shot_index, paths_to_file, sv_mode, false);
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
                                                            shot_index, paths_to_file, sv_mode, false);
                MbqcMeasurement lm = m;
                lm.qubit_idx = lq;
                lm.corrections.clear();
                compiling_mbqc(state, lm);
                for (const auto& c : m.corrections) {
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
                                                              shot_index, paths_to_file, sv_mode, false);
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

    // Compute compiled circuit resources (Scheme 1), same as run_one_shot.
    int shot_depth = 0;
    int shot_hs = 0;
    int shot_cx = 0;
    int shot_measured = static_cast<int>(state.pipc_Paulis.size()) - q_count;
    int nn = q_count + t_local;
    for (int p = q_count; p < static_cast<int>(state.pipc_Paulis.size()); ++p) {
        const auto& P = state.pipc_Paulis[p];
        int pauli_cx = 0;
        int pauli_hs = 2;
        int pauli_depth = 2;
        for (int j = 0; j < t_local; ++j) {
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
            static_cast<int>(state.all_outcomes.size() - init_outcomes.size())};
}

static ShotResult run_one_shot_mbqc(
        const MbqcPattern& pattern,
        bool dummy, int greedy_order, unsigned shot_seed,
        int shot_index, int paths_to_file, SvMode sv_mode) {
    const bool try_compact = pattern.rus_mode && pattern.t_count > 64 &&
                             shot_index >= paths_to_file &&
                             resolve_sv_mode(sv_mode, pattern.rus_mode) != SvMode::Eager;
    return run_one_shot_mbqc_impl(pattern, dummy, greedy_order, shot_seed,
                                  shot_index, paths_to_file, sv_mode, try_compact);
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

    // Create output directory.
    std::string output_dir = file_loc + "output";
    fs::create_directories(output_dir);

    // Pre-compute per-shot seeds for determinism regardless of thread count.
    std::vector<unsigned> shot_seeds(shots);
    if (seed == 0) {
        std::random_device rd;
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = rd();
    } else {
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = seed + static_cast<unsigned>(i);
    }

    // [P5] report Proposition 5 from the compiled circuit (not modelled: --h-gadget)
    const SkeletonCounts skel =
        use_h_gadget ? SkeletonCounts{} : dephased_skeleton_counts(msi.circuit_list, q_count);

    // [C5] Probe shot: dummy outcomes, own seed, before anything is allocated.  Its
    // LiveCount gives the compressed register size (report Proposition 4); fail
    // early if statevector mode would exceed the cap.
    const int live_probe = run_one_shot(clifford, q_count, t_count, first_gate_index, magic_blocks,
                                        true, greedy_order, shot_seeds.empty() ? 1u : shot_seeds[0],
                                        shots, 0, sv_mode).live_peak;
    if (!dummy && sv_eff == SvMode::Compressed && live_probe > COMPRESSED_MAX_LIVE)
        throw std::runtime_error("statevector mode (compressed): the live magic register "
                                 "needs " + std::to_string(live_probe) + " qubits, more than " +
                                 std::to_string(COMPRESSED_MAX_LIVE) + " (use --dummy)");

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
    std::map<int, int> measured_hist;
    int meas_ne_gadget = 0;
    int sv_max_live = 0;                     // [#2]
    int live_min = 0, live_max = 0, live_mismatch = 0;   // [C5]
    int skel_mismatch = 0;                                // [P5]
    const bool rus = msi.n_rot > 0;

    for (int shot = 0; shot < shots; ++shot) {
        const auto& sr = shot_results[shot];
        results[sr.outcome_str]++;
        sum_compiled_depth += sr.compiled_depth;
        sum_compiled_hs += sr.compiled_hs;
        sum_compiled_cx += sr.compiled_cx;
        sum_num_measured += sr.num_measured;
        sum_magic_weight += sr.sum_magic_weight;
        max_magic_weight = std::max(max_magic_weight, sr.max_magic_weight);
        sum_gadget_meas += sr.gadget_meas;
        rus_failures += sr.rus_failures;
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

    // Write histogram JSON.
    {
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
    result.n_t = msi.n_t;
    result.n_cs = msi.n_cs;
    result.n_ccz = msi.n_ccz;
    result.n_rot = msi.n_rot;                // [M5]
    result.n_rot_input = msi.n_rot_input;    // [2026-12-02]
    result.rus_ladder_len = msi.rus_ladder_len;
    result.n_rus_qubits = msi.n_rus_qubits;
    result.avg_gadget_meas = sum_gadget_meas / shots;
    result.rus_failures = rus_failures;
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

    // Create output directory.
    std::string output_dir = file_loc + "output";
    fs::create_directories(output_dir);

    // Pre-compute per-shot seeds for determinism regardless of thread count.
    std::vector<unsigned> shot_seeds(shots);
    if (seed == 0) {
        std::random_device rd;
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = rd();
    } else {
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = seed + static_cast<unsigned>(i);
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

    // Write histogram JSON.
    {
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
                  const MsiResult* prebuilt) {
    namespace fs = std::filesystem;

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
    MbqcPattern pattern = MbqcPattern::from_msi(msi);

    int q_count = pattern.q_count;
    int t_count = pattern.t_count;
    int cx_count = pattern.cx_count;
    int hs_count = pattern.hs_count;
    int nr_mmts  = pattern.nr_mmts;

    // Create output directory.
    std::string output_dir = file_loc + "output";
    fs::create_directories(output_dir);

    // Pre-compute per-shot seeds for determinism regardless of thread count.
    std::vector<unsigned> shot_seeds(shots);
    if (seed == 0) {
        std::random_device rd;
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = rd();
    } else {
        for (int i = 0; i < shots; ++i)
            shot_seeds[i] = seed + static_cast<unsigned>(i);
    }

    // [P5] report Proposition 5 from the compiled circuit (not modelled: --h-gadget)
    const SkeletonCounts skel =
        use_h_gadget ? SkeletonCounts{} : dephased_skeleton_counts(msi.circuit_list, q_count);

    // [C5] Probe shot: dummy outcomes, own seed, before anything is allocated.  Its
    // LiveCount gives the compressed register size (report Proposition 4); fail
    // early if statevector mode would exceed the cap.
    const int live_probe = run_one_shot_mbqc(pattern, true, greedy_order,
                                             shot_seeds.empty() ? 1u : shot_seeds[0],
                                             shots, 0, sv_mode).live_peak;
    if (!dummy && sv_eff == SvMode::Compressed && live_probe > COMPRESSED_MAX_LIVE)
        throw std::runtime_error("statevector mode (compressed): the live magic register "
                                 "needs " + std::to_string(live_probe) + " qubits, more than " +
                                 std::to_string(COMPRESSED_MAX_LIVE) + " (use --dummy)");

    auto wall_start = std::chrono::steady_clock::now();

    // Collect results from all shots.
    std::vector<ShotResult> shot_results(shots);

    int nthreads = std::max(1, std::min(num_threads, shots));

    // [review 2026-12-05, bug 7] One loop for both cases: run_in_blocks runs it inline for
    // one thread, else on the same static block partition as before; a worker's exception
    // is rethrown here after the join (it used to end the process in std::terminate).
    run_in_blocks(shots, nthreads, [&](int shot) {
        shot_results[shot] = run_one_shot_mbqc(
            pattern, dummy, greedy_order, shot_seeds[shot],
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
    std::map<int, int> measured_hist;
    int meas_ne_gadget = 0;
    int sv_max_live = 0;                     // [#2]
    int live_min = 0, live_max = 0, live_mismatch = 0;   // [C5]
    int skel_mismatch = 0;                                // [P5]
    const bool rus = msi.n_rot > 0;

    for (int shot = 0; shot < shots; ++shot) {
        const auto& sr = shot_results[shot];
        results[sr.outcome_str]++;
        sum_compiled_depth += sr.compiled_depth;
        sum_compiled_hs += sr.compiled_hs;
        sum_compiled_cx += sr.compiled_cx;
        sum_num_measured += sr.num_measured;
        sum_magic_weight += sr.sum_magic_weight;
        max_magic_weight = std::max(max_magic_weight, sr.max_magic_weight);
        sum_gadget_meas += sr.gadget_meas;
        rus_failures += sr.rus_failures;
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

    // Write histogram JSON.
    {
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
    result.n_t = msi.n_t;
    result.n_cs = msi.n_cs;
    result.n_ccz = msi.n_ccz;
    result.n_rot = msi.n_rot;                // [M5]
    result.n_rot_input = msi.n_rot_input;    // [2026-12-02]
    result.rus_ladder_len = msi.rus_ladder_len;
    result.n_rus_qubits = msi.n_rus_qubits;
    result.avg_gadget_meas = sum_gadget_meas / shots;
    result.rus_failures = rus_failures;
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
    fs::create_directories(output_dir);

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
    fs::create_directories(output_dir);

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
    return {r.outcome_str, r.live_peak};
}

SingleShot run_single_shot_mbqc(const MbqcPattern& pattern, bool dummy, int greedy_order,
                                unsigned seed, SvMode sv_mode) {
    const ShotResult r = run_one_shot_mbqc(pattern, dummy, greedy_order, seed, 0, 0, sv_mode);
    return {r.outcome_str, r.live_peak};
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
