#pragma once
// cuda_live_backend.h — Opt-in CUDA GPU LiveBackend for PBC-MinMem (Session 6).
//
// Zero-dependency header verified with `make check-gpu-headers` even on hosts
// without nvcc. Compile `cuda_live_backend.cu` on CUDA-capable workstations or
// HPC GPU nodes (e.g., MareNostrum 5 ACC H100) using `backends/gpu/Makefile`.

#include "live_backend.h"

#include <cstddef>
#include <cstdint>
#include <ostream>

class CudaLiveBackend final : public LiveBackend {
public:
    explicit CudaLiveBackend(int max_live = 31);
    ~CudaLiveBackend() override;

    CudaLiveBackend(const CudaLiveBackend&) = delete;
    CudaLiveBackend& operator=(const CudaLiveBackend&) = delete;

    int max_live_qubits() const override { return max_live_; }
    void begin_shot() override;
    void prepare(const MagicBlock& block) override;
    int measure_release(const LiveRead& read) override;
    void end_shot() noexcept override;

    int peak_live() const { return peak_live_; }
    uint64_t reads() const { return reads_; }
    void report(std::ostream& out) const;

private:
    int max_live_ = 31;
    int width_ = 0;
    int peak_live_ = 0;
    uint64_t sessions_ = 0;
    uint64_t prep_qubits_ = 0;
    uint64_t reads_ = 0;
    size_t buf_cap_ = 0;
    void* d_amps_ = nullptr;      // double2*
    void* d_scratch_ = nullptr;   // double2*
    double* d_partial_ = nullptr; // reduction workspace
    size_t partial_cap_ = 0;

    void ensure_capacity(size_t elems);
};
