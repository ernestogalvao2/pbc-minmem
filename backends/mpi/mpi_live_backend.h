#pragma once
// mpi_live_backend.h — Distributed MPI statevector LiveBackend (Session 6).
//
// Distributes the 2^W-amplitude live magic register across P = 2^r MPI ranks.
//   - Local qubits  0..loc-1  execute on each rank's SIMD Statevector kernels.
//   - Upper qubits  loc..W-1  are distributed across MPI ranks (MPI_Sendrecv /
//                             MPI_Allreduce / MPI_Alltoallv).
// In the steady-state HPC regime (W >= r), prepare() redistributes contiguous
// (rank, b) slices via non-blocking MPI_Isend/MPI_Irecv, and local-pivot
// measure_release() performs only a single 8-byte MPI_Allreduce for prob0.

#include "live_backend.h"
#include "statevector.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <vector>

class MpiStatevectorBackend final : public LiveBackend {
public:
    using Complex = Statevector::Complex;

    explicit MpiStatevectorBackend(MPI_Comm comm = MPI_COMM_WORLD, int max_live = 42)
        : comm_(comm), max_live_(std::min(63, max_live)) {
        MPI_Comm_rank(comm_, &rank_);
        MPI_Comm_size(comm_, &size_);
        if (size_ < 1 || (size_ & (size_ - 1)) != 0)
            throw std::invalid_argument("MPI backend requires a power-of-2 number of ranks");
        rank_bits_ = 0;
        while ((1 << rank_bits_) < size_) ++rank_bits_;
    }

    int max_live_qubits() const override { return max_live_; }
    int rank() const { return rank_; }
    int comm_size() const { return size_; }
    int peak_live() const { return peak_live_; }
    uint64_t reads() const { return reads_; }

    void begin_shot() override {
        width_ = 0;
        loc_ = 0;
        active_ranks_ = 1;
        amps_.clear();
        if (rank_ == 0) amps_.assign(1, {1.0, 0.0});
        ++sessions_;
    }

    void prepare(const MagicBlock& b) override {
        if (b.first != width_ || b.size != gadget_size(b.kind))
            throw std::logic_error("mpi: invalid magic block");
        if (width_ + b.size > max_live_)
            throw std::runtime_error("mpi: live register exceeds configured max_live");

        Complex blk_amps[8];
        const size_t bdim = block_amps(b, blk_amps);

        const int new_width = width_ + b.size;
        if (width_ >= rank_bits_) {
            // Steady-state regime: append qubits at TOP bits [width_, width_+b.size).
            // new_g = (b << width_) | (rank_ << loc_) | i maps each (rank_, b) slice of
            // length old_dim contiguously onto dst_r = new_g >> new_loc.
            const int new_loc = loc_ + b.size;
            const size_t old_dim = amps_.size();
            const size_t new_dim = old_dim * bdim;
            const uint64_t new_loc_mask = (size_t(1) << new_loc) - 1ULL;
            next_amps_.assign(new_dim, {0.0, 0.0});

            std::vector<MPI_Request> reqs;
            std::vector<std::vector<Complex>> send_bufs;
            send_bufs.reserve(bdim);

            // Post all non-blocking sends (skipping self, copied directly).
            for (size_t bi = 0; bi < bdim; ++bi) {
                const uint64_t base_g = (uint64_t(bi) << width_) | (uint64_t(rank_) << loc_);
                const int dst_r = static_cast<int>(base_g >> new_loc);
                const size_t dst_off = static_cast<size_t>(base_g & new_loc_mask);
                if (dst_r == rank_) {
                    const double fr = blk_amps[bi].real(), fi = blk_amps[bi].imag();
                    for (size_t i = 0; i < old_dim; ++i) {
                        const double sr = amps_[i].real(), si = amps_[i].imag();
                        next_amps_[dst_off + i] = {sr * fr - si * fi, sr * fi + si * fr};
                    }
                } else {
                    send_bufs.emplace_back(old_dim);
                    auto& sb = send_bufs.back();
                    const double fr = blk_amps[bi].real(), fi = blk_amps[bi].imag();
                    for (size_t i = 0; i < old_dim; ++i) {
                        const double sr = amps_[i].real(), si = amps_[i].imag();
                        sb[i] = {sr * fr - si * fi, sr * fi + si * fr};
                    }
                    MPI_Request req;
                    MPI_Isend(sb.data(), static_cast<int>(2 * old_dim), MPI_DOUBLE,
                              dst_r, static_cast<int>(bi), comm_, &req);
                    reqs.push_back(req);
                }
            }

            // Post matching receives for every (src_r, bi) landing on this rank.
            const size_t n_chunks = new_dim / old_dim;
            for (size_t c = 0; c < n_chunks; ++c) {
                const uint64_t dst_off = c * old_dim;
                const uint64_t new_g = (uint64_t(rank_) << new_loc) | dst_off;
                const int bi = static_cast<int>(new_g >> width_);
                const int src_r = static_cast<int>((new_g & ((uint64_t(1) << width_) - 1ULL)) >> loc_);
                if (src_r == rank_) continue;
                MPI_Request req;
                MPI_Irecv(next_amps_.data() + dst_off, static_cast<int>(2 * old_dim), MPI_DOUBLE,
                          src_r, bi, comm_, &req);
                reqs.push_back(req);
            }
            if (!reqs.empty()) MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
            amps_.swap(next_amps_);
            loc_ = new_loc;
            active_ranks_ = size_;
        } else {
            // Startup regime (W < rank_bits): gather tiny vector on rank 0, tensor, scatter.
            std::vector<Complex> full = gather_all();
            if (rank_ == 0) {
                const size_t old_dim = full.size();
                std::vector<Complex> expanded(old_dim * bdim);
                sv_tensor_magic_block(full.data(), old_dim, blk_amps, bdim, expanded.data());
                full.swap(expanded);
            }
            scatter_from_root(full, new_width);
        }

        width_ = new_width;
        prep_qubits_ += b.size;
        peak_live_ = std::max(peak_live_, width_);
    }

    int measure_release(const LiveRead& r) override {
        if (width_ != r.width || r.pivot < 0 || r.pivot >= width_ ||
            (r.h & r.sh) || (width_ < 64 && ((r.h | r.sh | r.controls) >> width_)) ||
            ((r.controls >> r.pivot) & 1ULL))
            throw std::logic_error("mpi: invalid read");

        // 1. Apply local H / HS masks via SIMD kernels on every active rank.
        const uint64_t loc_mask = (loc_ >= 64) ? ~uint64_t(0) : ((uint64_t(1) << loc_) - 1ULL);
        const bool is_active = (rank_ < active_ranks_);
        if (is_active) {
            sv_apply_h_hs_masks(amps_.data(), amps_.size(), r.h & loc_mask, r.sh & loc_mask);
        }

        // 2. Apply distributed H / HS on qubits in [loc_, width_).
        uint64_t hi_mask = (r.h | r.sh) & ~loc_mask;
        while (hi_mask) {
            const int q = __builtin_ctzll(hi_mask);
            hi_mask &= hi_mask - 1ULL;
            const bool is_hs = ((r.sh >> q) & 1ULL) != 0;
            if (is_active) {
                apply_distributed_1q(q - loc_, is_hs);
            }
        }

        // 3. Global probability P(parity == 0) via single 8-byte MPI_Allreduce.
        const uint64_t S_mask = r.controls | (uint64_t(1) << r.pivot);
        double local_pk0 = 0.0;
        if (is_active) {
            const uint64_t rank_par = static_cast<uint64_t>(
                __builtin_parityll(static_cast<uint64_t>(rank_) & (S_mask >> loc_)));
            const uint64_t s_lo = S_mask & loc_mask;
            const size_t n = amps_.size();
            for (size_t i = 0; i < n; ++i) {
                const uint64_t par = rank_par ^ static_cast<uint64_t>(
                    __builtin_parityll(static_cast<uint64_t>(i) & s_lo));
                if (par == 0) {
                    const double re = amps_[i].real(), im = amps_[i].imag();
                    local_pk0 += re * re + im * im;
                }
            }
        }
        double pk0 = 0.0;
        MPI_Allreduce(&local_pk0, &pk0, 1, MPI_DOUBLE, MPI_SUM, comm_);
        pk0 = std::clamp(pk0, 0.0, 1.0);

        const int bit = r.reverse_draw ? (r.uniform < 1.0 - pk0) : (r.uniform >= pk0);
        const double weight = bit ? (1.0 - pk0) : pk0;
        if (!(weight > 0.0))
            throw std::runtime_error("mpi: empty projection");
        const double inv_norm = 1.0 / std::sqrt(weight);
        const int new_width = width_ - 1;

        // 4. Project and remove pivot.
        if (width_ <= rank_bits_) {
            // Tiny shutdown regime: gather onto rank 0, shrink, scatter.
            std::vector<Complex> full = gather_all();
            if (rank_ == 0) {
                const uint64_t other = S_mask & ~(uint64_t(1) << r.pivot);
                std::vector<Complex> shrunk(full.size() / 2);
                sv_fused_shrink(full.data(), full.size(), r.pivot, other,
                                static_cast<uint64_t>(bit), inv_norm, shrunk.data());
                full.swap(shrunk);
            }
            scatter_from_root(full, new_width);
        } else if (r.pivot < loc_) {
            // Steady-state local pivot: zero MPI communication!
            const uint64_t rank_par = static_cast<uint64_t>(
                __builtin_parityll(static_cast<uint64_t>(rank_) & (S_mask >> loc_)));
            const uint64_t other_lo = (S_mask & loc_mask) & ~(uint64_t(1) << r.pivot);
            next_amps_.resize(amps_.size() / 2);
            sv_fused_shrink(amps_.data(), amps_.size(), r.pivot, other_lo,
                            static_cast<uint64_t>(bit) ^ rank_par, inv_norm, next_amps_.data());
            amps_.swap(next_amps_);
            loc_ = new_width - rank_bits_;
            active_ranks_ = size_;
        } else {
            // Steady-state distributed pivot (r.pivot >= loc_): exact sparse Alltoallv.
            project_release_distributed_pivot(r.pivot, S_mask, bit, inv_norm);
            loc_ = new_width - rank_bits_;
            active_ranks_ = size_;
        }

        width_ = new_width;
        ++reads_;
        return bit;
    }

    void end_shot() noexcept override {
        amps_.clear();
        width_ = 0;
        loc_ = 0;
        active_ranks_ = 1;
    }

    void report(std::ostream& out) const {
        if (rank_ != 0) return;
        out << "MPI backend: {\"schema\":1,\"backend\":\"mpi-statevector\""
            << ",\"ranks\":" << size_
            << ",\"sessions\":" << sessions_
            << ",\"peak_live\":" << peak_live_
            << ",\"prepared_qubits\":" << prep_qubits_
            << ",\"read_release\":" << reads_ << "}\n";
    }

private:
    MPI_Comm comm_;
    int rank_ = 0;
    int size_ = 1;
    int rank_bits_ = 0;
    int max_live_ = 42;
    int width_ = 0;
    int loc_ = 0;
    int active_ranks_ = 1;
    std::vector<Complex> amps_;
    std::vector<Complex> next_amps_;
    std::vector<Complex> recv_buf_;
    uint64_t sessions_ = 0;
    uint64_t prep_qubits_ = 0;
    uint64_t reads_ = 0;
    int peak_live_ = 0;

    static size_t block_amps(const MagicBlock& blk, Complex out[8]) {
        constexpr double S2 = 0.7071067811865475;
        constexpr double S8 = 0.3535533905932738;
        switch (blk.kind) {
            case GadgetKind::T:
                out[0] = {S2, 0.0}; out[1] = {0.5, 0.5}; return 2;
            case GadgetKind::Tdg:
                out[0] = {S2, 0.0}; out[1] = {0.5, -0.5}; return 2;
            case GadgetKind::CS:
                out[0] = {0.5, 0.0}; out[1] = {0.5, 0.0}; out[2] = {0.5, 0.0}; out[3] = {0.0, 0.5}; return 4;
            case GadgetKind::CSdg:
                out[0] = {0.5, 0.0}; out[1] = {0.5, 0.0}; out[2] = {0.5, 0.0}; out[3] = {0.0, -0.5}; return 4;
            case GadgetKind::CCZ:
                for (int i = 0; i < 7; ++i) out[i] = {S8, 0.0};
                out[7] = {-S8, 0.0}; return 8;
            case GadgetKind::Rot:
                out[0] = {S2, 0.0}; out[1] = {S2 * std::cos(blk.angle), S2 * std::sin(blk.angle)}; return 2;
        }
        throw std::logic_error("mpi: unknown GadgetKind");
    }

    void apply_distributed_1q(int dbit_pos, bool is_hs) {
        constexpr double INV_S2 = 0.7071067811865475;
        const int dbit = 1 << dbit_pos;
        const int partner = rank_ ^ dbit;
        const bool is_hi = (rank_ & dbit) != 0;
        const size_t n = amps_.size();
        recv_buf_.resize(n);
        MPI_Sendrecv(amps_.data(), static_cast<int>(2 * n), MPI_DOUBLE, partner, 0,
                     recv_buf_.data(), static_cast<int>(2 * n), MPI_DOUBLE, partner, 0,
                     comm_, MPI_STATUS_IGNORE);
        if (!is_hi) {
            for (size_t i = 0; i < n; ++i) {
                const Complex a = amps_[i];
                Complex b = recv_buf_[i];
                if (is_hs) b = Complex(-b.imag(), b.real());
                amps_[i] = (a + b) * INV_S2;
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                const Complex a = recv_buf_[i];
                Complex b = amps_[i];
                if (is_hs) b = Complex(-b.imag(), b.real());
                amps_[i] = (a - b) * INV_S2;
            }
        }
    }

    void project_release_distributed_pivot(int pivot, uint64_t S_mask, int bit, double inv_norm) {
        const int new_loc = loc_ - 1;
        const size_t new_n = size_t(1) << new_loc;
        const uint64_t new_loc_mask = new_n - 1ULL;
        const uint64_t low_p = (uint64_t(1) << pivot) - 1ULL;

        std::vector<int> scount(size_, 0);
        std::vector<std::vector<uint64_t>> send_idx(size_);
        std::vector<std::vector<double>> send_val(size_);

        const uint64_t g_base = static_cast<uint64_t>(rank_) << loc_;
        const size_t n = amps_.size();
        for (size_t i = 0; i < n; ++i) {
            const uint64_t g = g_base | static_cast<uint64_t>(i);
            if (__builtin_parityll(g & S_mask) != bit) continue;
            const uint64_t g_new = (g & low_p) | ((g >> 1) & ~low_p);
            const int dst_r = static_cast<int>(g_new >> new_loc);
            const uint64_t dst_i = g_new & new_loc_mask;
            send_idx[dst_r].push_back(dst_i);
            send_val[dst_r].push_back(amps_[i].real() * inv_norm);
            send_val[dst_r].push_back(amps_[i].imag() * inv_norm);
            ++scount[dst_r];
        }

        std::vector<int> rcount(size_, 0);
        MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, comm_);

        std::vector<int> sdisp(size_, 0), rdisp(size_, 0);
        std::vector<int> scount_d(size_, 0), rcount_d(size_, 0);
        std::vector<int> sdisp_d(size_, 0), rdisp_d(size_, 0);
        int tot_s = 0, tot_r = 0;
        for (int p = 0; p < size_; ++p) {
            sdisp[p] = tot_s; sdisp_d[p] = 2 * tot_s; scount_d[p] = 2 * scount[p];
            rdisp[p] = tot_r; rdisp_d[p] = 2 * tot_r; rcount_d[p] = 2 * rcount[p];
            tot_s += scount[p];
            tot_r += rcount[p];
        }
        std::vector<uint64_t> flat_sidx(tot_s), flat_ridx(tot_r);
        std::vector<double> flat_sval(2 * tot_s), flat_rval(2 * tot_r);
        for (int p = 0; p < size_; ++p) {
            std::copy(send_idx[p].begin(), send_idx[p].end(), flat_sidx.begin() + sdisp[p]);
            std::copy(send_val[p].begin(), send_val[p].end(), flat_sval.begin() + sdisp_d[p]);
        }

        MPI_Alltoallv(flat_sidx.data(), scount.data(), sdisp.data(), MPI_UINT64_T,
                      flat_ridx.data(), rcount.data(), rdisp.data(), MPI_UINT64_T, comm_);
        MPI_Alltoallv(flat_sval.data(), scount_d.data(), sdisp_d.data(), MPI_DOUBLE,
                      flat_rval.data(), rcount_d.data(), rdisp_d.data(), MPI_DOUBLE, comm_);

        next_amps_.assign(new_n, {0.0, 0.0});
        for (int k = 0; k < tot_r; ++k) {
            next_amps_[static_cast<size_t>(flat_ridx[k])] = {flat_rval[2 * k], flat_rval[2 * k + 1]};
        }
        amps_.swap(next_amps_);
    }

    std::vector<Complex> gather_all() const {
        const int my_d = (rank_ < active_ranks_) ? static_cast<int>(2 * amps_.size()) : 0;
        std::vector<int> counts(size_, 0), displs(size_, 0);
        MPI_Gather(&my_d, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm_);
        int total = 0;
        if (rank_ == 0) {
            for (int p = 0; p < size_; ++p) { displs[p] = total; total += counts[p]; }
        }
        std::vector<Complex> full;
        if (rank_ == 0) full.resize(total / 2);
        MPI_Gatherv(amps_.data(), my_d, MPI_DOUBLE,
                    full.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, comm_);
        return full;
    }

    void scatter_from_root(const std::vector<Complex>& full, int new_width) {
        active_ranks_ = 1 << std::min(new_width, rank_bits_);
        loc_ = std::max(0, new_width - rank_bits_);
        const size_t my_n = (rank_ < active_ranks_) ? (size_t(1) << loc_) : 0;
        std::vector<int> counts(size_, 0), displs(size_, 0);
        const int my_d = static_cast<int>(2 * my_n);
        MPI_Gather(&my_d, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm_);
        if (rank_ == 0) {
            int off = 0;
            for (int p = 0; p < size_; ++p) { displs[p] = off; off += counts[p]; }
        }
        amps_.resize(my_n);
        MPI_Scatterv(rank_ == 0 ? full.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
                     amps_.data(), my_d, MPI_DOUBLE, 0, comm_);
    }
};
