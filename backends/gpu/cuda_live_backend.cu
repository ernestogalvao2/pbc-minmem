// cuda_live_backend.cu — CUDA GPU kernels for CudaLiveBackend.
//
// Persistent ping-pong device buffers eliminate per-step cudaMalloc/cudaFree.
//   - Low qubits (0..9) run in one shared-memory kernel pass (16 KB / block).
//   - High qubits (>= 10) execute strided butterfly kernels.
//   - Fused parity prob0 uses warp-shuffle + atomicAdd reduction.
//   - Fused shrink compacts surviving amplitudes directly into d_scratch_.

#include "cuda_live_backend.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("cuda: ") + what + ": " + cudaGetErrorString(err));
}

__device__ __forceinline__ double2 mul_c(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ double2 mul_i(double2 v) {
    return make_double2(-v.y, v.x);
}

__global__ void k_tensor_block(const double2* __restrict__ src, size_t old_dim,
                               const double2* __restrict__ blk, size_t bdim,
                               double2* __restrict__ dst) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = old_dim * bdim;
    if (idx >= total) return;
    const size_t b = idx / old_dim;
    const size_t i = idx % old_dim;
    dst[idx] = mul_c(src[i], blk[b]);
}

// 1024-complex (16 KB) shared-memory fused kernel for low qubits 0..9.
__global__ void k_apply_low_h_hs(double2* __restrict__ amps, size_t dim,
                                 uint64_t lo_x, uint64_t lo_y) {
    __shared__ double2 smem[1024];
    const size_t base = static_cast<size_t>(blockIdx.x) * 1024;
    if (base >= dim) return;
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += blockDim.x) {
        if (base + i < dim) smem[i] = amps[base + i];
    }
    __syncthreads();

    constexpr double INV_S2 = 0.7071067811865475;
    uint64_t m = lo_x | lo_y;
    while (m) {
        const int q = __ffsll(static_cast<long long>(m)) - 1;
        m &= m - 1ULL;
        const bool is_hs = ((lo_y >> q) & 1ULL) != 0;
        const int step = 1 << q;
        for (int p = tid; p < 512; p += blockDim.x) {
            const int i0 = ((p >> q) << (q + 1)) | (p & (step - 1));
            const int i1 = i0 | step;
            double2 a = smem[i0];
            double2 b = smem[i1];
            if (is_hs) b = mul_i(b);
            smem[i0] = make_double2((a.x + b.x) * INV_S2, (a.y + b.y) * INV_S2);
            smem[i1] = make_double2((a.x - b.x) * INV_S2, (a.y - b.y) * INV_S2);
        }
        __syncthreads();
    }
    for (int i = tid; i < 1024; i += blockDim.x) {
        if (base + i < dim) amps[base + i] = smem[i];
    }
}

__global__ void k_apply_hi_1q(double2* __restrict__ amps, size_t half, int q, bool is_hs) {
    const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= half) return;
    const size_t step = size_t(1) << q;
    const size_t i0 = ((p >> q) << (q + 1)) | (p & (step - 1));
    const size_t i1 = i0 | step;
    constexpr double INV_S2 = 0.7071067811865475;
    double2 a = amps[i0];
    double2 b = amps[i1];
    if (is_hs) b = mul_i(b);
    amps[i0] = make_double2((a.x + b.x) * INV_S2, (a.y + b.y) * INV_S2);
    amps[i1] = make_double2((a.x - b.x) * INV_S2, (a.y - b.y) * INV_S2);
}

__global__ void k_fused_prob0(const double2* __restrict__ amps, size_t dim,
                              uint64_t S_mask, double* __restrict__ out_sum) {
    double acc = 0.0;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < dim; i += stride) {
        if ((__popcll(static_cast<unsigned long long>(i & S_mask)) & 1) == 0) {
            const double2 v = amps[i];
            acc += v.x * v.x + v.y * v.y;
        }
    }
    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    if ((threadIdx.x & 31) == 0) atomicAdd(out_sum, acc);
}

__global__ void k_fused_shrink(const double2* __restrict__ amps, size_t half,
                               int k, uint64_t other_mask, uint64_t bit,
                               double inv_norm, double2* __restrict__ out) {
    const size_t o = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (o >= half) return;
    const size_t step = size_t(1) << k;
    const size_t lo = o & (step - 1);
    const size_t base_idx = ((o - lo) << 1) | lo;
    const uint64_t par = bit ^ static_cast<uint64_t>(
        __popcll(static_cast<unsigned long long>(base_idx & other_mask)) & 1);
    const double2 v = amps[base_idx | (static_cast<size_t>(par) << k)];
    out[o] = make_double2(v.x * inv_norm, v.y * inv_norm);
}

}  // namespace

CudaLiveBackend::CudaLiveBackend(int max_live) : max_live_(std::min(63, max_live)) {}

CudaLiveBackend::~CudaLiveBackend() {
    if (d_amps_) cudaFree(d_amps_);
    if (d_scratch_) cudaFree(d_scratch_);
    if (d_partial_) cudaFree(d_partial_);
}

void CudaLiveBackend::ensure_capacity(size_t elems) {
    if (elems <= buf_cap_) return;
    void* new_amps = nullptr;
    void* new_scratch = nullptr;
    cuda_check(cudaMalloc(&new_amps, elems * sizeof(double2)), "cudaMalloc d_amps");
    cuda_check(cudaMalloc(&new_scratch, elems * sizeof(double2)), "cudaMalloc d_scratch");
    if (d_amps_ && width_ >= 0) {
        const size_t cur_dim = size_t(1) << width_;
        if (cur_dim <= buf_cap_) {
            cuda_check(cudaMemcpy(new_amps, d_amps_, cur_dim * sizeof(double2), cudaMemcpyDeviceToDevice),
                       "preserve d_amps on grow");
        }
    }
    if (d_amps_) cudaFree(d_amps_);
    if (d_scratch_) cudaFree(d_scratch_);
    d_amps_ = new_amps;
    d_scratch_ = new_scratch;
    buf_cap_ = elems;
}

void CudaLiveBackend::begin_shot() {
    width_ = 0;
    ensure_capacity(1024);
    if (!d_partial_) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_partial_), sizeof(double)), "cudaMalloc d_partial");
        partial_cap_ = 1;
    }
    double2 one = make_double2(1.0, 0.0);
    cuda_check(cudaMemcpy(d_amps_, &one, sizeof(double2), cudaMemcpyHostToDevice), "init |0>");
    width_ = 0;
    ++sessions_;
}

void CudaLiveBackend::prepare(const MagicBlock& b) {
    if (b.first != width_ || b.size != gadget_size(b.kind))
        throw std::logic_error("cuda: invalid magic block");
    if (width_ + b.size > max_live_)
        throw std::runtime_error("cuda: exceeds max_live");

    constexpr double S2 = 0.7071067811865475;
    constexpr double S8 = 0.3535533905932738;
    double2 h_blk[8];
    size_t bdim = 2;
    switch (b.kind) {
        case GadgetKind::T:    h_blk[0] = {S2, 0}; h_blk[1] = {0.5, 0.5}; bdim = 2; break;
        case GadgetKind::Tdg:  h_blk[0] = {S2, 0}; h_blk[1] = {0.5, -0.5}; bdim = 2; break;
        case GadgetKind::CS:   h_blk[0] = {0.5, 0}; h_blk[1] = {0.5, 0}; h_blk[2] = {0.5, 0}; h_blk[3] = {0, 0.5}; bdim = 4; break;
        case GadgetKind::CSdg: h_blk[0] = {0.5, 0}; h_blk[1] = {0.5, 0}; h_blk[2] = {0.5, 0}; h_blk[3] = {0, -0.5}; bdim = 4; break;
        case GadgetKind::CCZ:  for (int i = 0; i < 7; ++i) h_blk[i] = {S8, 0}; h_blk[7] = {-S8, 0}; bdim = 8; break;
        case GadgetKind::Rot:  h_blk[0] = {S2, 0}; h_blk[1] = {S2 * std::cos(b.angle), S2 * std::sin(b.angle)}; bdim = 2; break;
    }

    const size_t old_dim = size_t(1) << width_;
    const size_t new_dim = old_dim * bdim;
    ensure_capacity(new_dim);
    double2* d_blk = nullptr;
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_blk), bdim * sizeof(double2)), "cudaMalloc d_blk");
    cuda_check(cudaMemcpy(d_blk, h_blk, bdim * sizeof(double2), cudaMemcpyHostToDevice), "copy blk");

    const int blk_sz = 256;
    const int grid = static_cast<int>((new_dim + blk_sz - 1) / blk_sz);
    k_tensor_block<<<grid, blk_sz>>>(static_cast<double2*>(d_amps_), old_dim, d_blk, bdim,
                                     static_cast<double2*>(d_scratch_));
    cuda_check(cudaGetLastError(), "k_tensor_block");
    cudaFree(d_blk);
    std::swap(d_amps_, d_scratch_);

    width_ += b.size;
    prep_qubits_ += b.size;
    peak_live_ = std::max(peak_live_, width_);
}

int CudaLiveBackend::measure_release(const LiveRead& r) {
    const size_t dim = size_t(1) << width_;
    const size_t half = dim >> 1;
    const uint64_t lo_mask = 1023ULL;
    const uint64_t lo_x = r.h & lo_mask;
    const uint64_t lo_y = r.sh & lo_mask;
    if (lo_x | lo_y) {
        const int blocks = static_cast<int>((dim + 1023) / 1024);
        k_apply_low_h_hs<<<blocks, 256>>>(static_cast<double2*>(d_amps_), dim, lo_x, lo_y);
    }
    uint64_t hi = (r.h | r.sh) & ~lo_mask;
    while (hi) {
        const int q = __builtin_ctzll(hi);
        hi &= hi - 1ULL;
        const bool is_hs = ((r.sh >> q) & 1ULL) != 0;
        const int grid = static_cast<int>((half + 255) / 256);
        k_apply_hi_1q<<<grid, 256>>>(static_cast<double2*>(d_amps_), half, q, is_hs);
    }

    const uint64_t S_mask = r.controls | (uint64_t(1) << r.pivot);
    cuda_check(cudaMemset(d_partial_, 0, sizeof(double)), "zero prob0");
    const int pgrid = static_cast<int>(std::min<size_t>(1024, (dim + 255) / 256));
    k_fused_prob0<<<pgrid, 256>>>(static_cast<double2*>(d_amps_), dim, S_mask, d_partial_);
    double p0 = 0.0;
    cuda_check(cudaMemcpy(&p0, d_partial_, sizeof(double), cudaMemcpyDeviceToHost), "copy prob0");
    p0 = std::clamp(p0, 0.0, 1.0);

    const int bit = r.reverse_draw ? (r.uniform < 1.0 - p0) : (r.uniform >= p0);
    const double weight = bit ? (1.0 - p0) : p0;
    if (!(weight > 0.0)) throw std::runtime_error("cuda: empty projection");
    const double inv_norm = 1.0 / std::sqrt(weight);

    const uint64_t other = r.controls;
    const int sgrid = static_cast<int>((half + 255) / 256);
    k_fused_shrink<<<sgrid, 256>>>(static_cast<double2*>(d_amps_), half, r.pivot, other,
                                   static_cast<uint64_t>(bit), inv_norm,
                                   static_cast<double2*>(d_scratch_));
    cuda_check(cudaGetLastError(), "k_fused_shrink");
    std::swap(d_amps_, d_scratch_);

    --width_;
    ++reads_;
    return bit;
}

void CudaLiveBackend::end_shot() noexcept { width_ = 0; }

void CudaLiveBackend::report(std::ostream& out) const {
    out << "CUDA backend: {\"schema\":1,\"backend\":\"cuda-live\""
        << ",\"sessions\":" << sessions_
        << ",\"peak_live\":" << peak_live_
        << ",\"prepared_qubits\":" << prep_qubits_
        << ",\"read_release\":" << reads_ << "}\n";
}
