// statevector.cpp — Minimal statevector simulator with portable multi-ISA SIMD
// (ARM64 NEON, x86-64 AVX2+FMA, and portable C++17 scalar fallback),
// two-level L1/L2 cache blocking, branchless 4-element parity kernels,
// deferred-top fusion primitives, and optional intra-shot multithreading.

#include "statevector.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#  define PBC_SV_NEON 1
#  include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#  if defined(__AVX2__) && defined(__FMA__)
#    define PBC_SV_AVX2_DIRECT 1
#  elif defined(__GNUC__) || defined(__clang__)
#    define PBC_SV_AVX2_RUNTIME 1
#  endif
#endif

static constexpr double INV_SQRT2 = 0.7071067811865475;
static constexpr size_t LOW_BITS = 10;
static constexpr size_t TILE_DIM = size_t(1) << LOW_BITS;  // 1024 complex = 16 KB (L1)
static constexpr size_t L2_BITS = 13;
static constexpr size_t L2_DIM = size_t(1) << L2_BITS;     // 8192 complex = 128 KB (L2)
static constexpr size_t HI_CHUNK = 256;                    // avoid L1 set-aliasing on high strides
static constexpr size_t PAR_MIN_DIM = size_t(1) << 16;     // 65,536 complex = 1 MB

namespace {

// ---------- Lightweight persistent intra-shot worker pool ----------
class IntraShotPool {
    std::mutex exec_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    std::function<void(int, int)> task_;
    int active_threads_ = 0;
    int pending_ = 0;
    uint64_t epoch_ = 0;
    bool stopping_ = false;

    void ensure_workers(int nthreads) {
        while (static_cast<int>(workers_.size()) + 1 < nthreads) {
            const int tid = static_cast<int>(workers_.size()) + 1;
            workers_.emplace_back([this, tid]() {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int, int)> fn;
                    int nt = 0;
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_work_.wait(lk, [&]() { return stopping_ || epoch_ != seen; });
                        if (stopping_) return;
                        seen = epoch_;
                        if (tid >= active_threads_) continue;
                        fn = task_;
                        nt = active_threads_;
                    }
                    fn(tid, nt);
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        if (--pending_ == 0) cv_done_.notify_one();
                    }
                }
            });
        }
    }

public:
    ~IntraShotPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stopping_ = true;
            ++epoch_;
        }
        cv_work_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    template <typename Fn>
    void run(int nthreads, Fn&& fn) {
        if (nthreads <= 1) {
            fn(0, 1);
            return;
        }
        std::unique_lock<std::mutex> exec_lk(exec_mtx_, std::try_to_lock);
        if (!exec_lk.owns_lock()) {
            fn(0, 1);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            ensure_workers(nthreads);
            active_threads_ = nthreads;
            pending_ = nthreads - 1;
            task_ = std::ref(fn);
            ++epoch_;
        }
        cv_work_.notify_all();
        fn(0, nthreads);
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return pending_ == 0; });
            task_ = nullptr;
        }
    }
};

IntraShotPool& sv_pool() {
    static IntraShotPool pool;
    return pool;
}

inline int clamp_sv_threads(int sv_threads, size_t dim) {
    if (sv_threads <= 1 || dim < PAR_MIN_DIM) return 1;
    return sv_threads;
}

// ---------- Scalar fallback kernels ----------
namespace scalar {

[[maybe_unused]] inline void h_q0(double* __restrict__ ptr, size_t dim) {
    for (size_t base = 0; base < dim; base += 2) {
        const size_t k = 2 * base;
        const double ar = ptr[k], ai = ptr[k + 1];
        const double br = ptr[k + 2], bi = ptr[k + 3];
        ptr[k]     = (ar + br) * INV_SQRT2;
        ptr[k + 1] = (ai + bi) * INV_SQRT2;
        ptr[k + 2] = (ar - br) * INV_SQRT2;
        ptr[k + 3] = (ai - bi) * INV_SQRT2;
    }
}

[[maybe_unused]] inline void hs_q0(double* __restrict__ ptr, size_t dim) {
    for (size_t base = 0; base < dim; base += 2) {
        const size_t k = 2 * base;
        const double ar = ptr[k], ai = ptr[k + 1];
        const double br = -ptr[k + 3], bi = ptr[k + 2];
        ptr[k]     = (ar + br) * INV_SQRT2;
        ptr[k + 1] = (ai + bi) * INV_SQRT2;
        ptr[k + 2] = (ar - br) * INV_SQRT2;
        ptr[k + 3] = (ai - bi) * INV_SQRT2;
    }
}

[[maybe_unused]] inline void h_range(double* __restrict__ p0, double* __restrict__ p1, size_t n) {
    for (size_t j = 0; j < n; ++j) {
        const double ar = p0[2 * j], ai = p0[2 * j + 1];
        const double br = p1[2 * j], bi = p1[2 * j + 1];
        p0[2 * j]     = (ar + br) * INV_SQRT2;
        p0[2 * j + 1] = (ai + bi) * INV_SQRT2;
        p1[2 * j]     = (ar - br) * INV_SQRT2;
        p1[2 * j + 1] = (ai - bi) * INV_SQRT2;
    }
}

[[maybe_unused]] inline void hs_range(double* __restrict__ p0, double* __restrict__ p1, size_t n) {
    for (size_t j = 0; j < n; ++j) {
        const double ar = p0[2 * j], ai = p0[2 * j + 1];
        const double br = -p1[2 * j + 1], bi = p1[2 * j];
        p0[2 * j]     = (ar + br) * INV_SQRT2;
        p0[2 * j + 1] = (ai + bi) * INV_SQRT2;
        p1[2 * j]     = (ar - br) * INV_SQRT2;
        p1[2 * j + 1] = (ai - bi) * INV_SQRT2;
    }
}

[[maybe_unused]] inline void butterfly2_range(double* __restrict__ p00, double* __restrict__ p01,
                                              double* __restrict__ p10, double* __restrict__ p11,
                                              size_t n, bool p_hs, bool q_hs) {
    for (size_t j = 0; j < n; ++j) {
        const size_t k = 2 * j;
        const double ar = p00[k], ai = p00[k + 1];
        double br = p01[k], bi = p01[k + 1];
        const double cr = p10[k], ci = p10[k + 1];
        double dr = p11[k], di = p11[k + 1];
        if (p_hs) {
            double t = -bi; bi = br; br = t;
            t = -di; di = dr; dr = t;
        }
        const double u0r = ar + br, u0i = ai + bi;
        const double u1r = ar - br, u1i = ai - bi;
        double u2r = cr + dr, u2i = ci + di;
        double u3r = cr - dr, u3i = ci - di;
        if (q_hs) {
            double t = -u2i; u2i = u2r; u2r = t;
            t = -u3i; u3i = u3r; u3r = t;
        }
        p00[k]     = (u0r + u2r) * 0.5;
        p00[k + 1] = (u0i + u2i) * 0.5;
        p01[k]     = (u1r + u3r) * 0.5;
        p01[k + 1] = (u1i + u3i) * 0.5;
        p10[k]     = (u0r - u2r) * 0.5;
        p10[k + 1] = (u0i - u2i) * 0.5;
        p11[k]     = (u1r - u3r) * 0.5;
        p11[k + 1] = (u1i - u3i) * 0.5;
    }
}

[[maybe_unused]] inline void phase_range(double* __restrict__ p, size_t n, double pr, double pi) {
    for (size_t j = 0; j < n; ++j) {
        const double r = p[2 * j], i = p[2 * j + 1];
        p[2 * j]     = r * pr - i * pi;
        p[2 * j + 1] = r * pi + i * pr;
    }
}

[[maybe_unused]] inline void s_range(double* __restrict__ p, size_t n) {
    for (size_t j = 0; j < n; ++j) {
        const double r = p[2 * j], i = p[2 * j + 1];
        p[2 * j]     = -i;
        p[2 * j + 1] = r;
    }
}

[[maybe_unused]] inline void cscale_copy(const double* __restrict__ src, double* __restrict__ dst,
                                         size_t n, double fr, double fi) {
    for (size_t j = 0; j < n; ++j) {
        const double r = src[2 * j], i = src[2 * j + 1];
        dst[2 * j]     = r * fr - i * fi;
        dst[2 * j + 1] = r * fi + i * fr;
    }
}

[[maybe_unused]] inline void scale_range(double* __restrict__ p, size_t n, double inv) {
    const size_t m = 2 * n;
    for (size_t j = 0; j < m; ++j) p[j] *= inv;
}

[[maybe_unused]] inline void scale_copy(const double* __restrict__ src, double* __restrict__ dst,
                                        size_t n, double inv) {
    const size_t m = 2 * n;
    for (size_t j = 0; j < m; ++j) dst[j] = src[j] * inv;
}

[[maybe_unused]] inline void zero_range(double* __restrict__ p, size_t n) {
    const size_t m = 2 * n;
    for (size_t j = 0; j < m; ++j) p[j] = 0.0;
}

[[maybe_unused]] inline double sum_norm_sq(const double* __restrict__ p, size_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0;
    const size_t m = 2 * n;
    for (; i + 4 <= m; i += 4) {
        s0 += p[i] * p[i];
        s1 += p[i + 1] * p[i + 1];
        s2 += p[i + 2] * p[i + 2];
        s3 += p[i + 3] * p[i + 3];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; i < m; ++i) sum += p[i] * p[i];
    return sum;
}

}  // namespace scalar

// ---------- ARM64 NEON kernels ----------
#if defined(PBC_SV_NEON)
namespace neon {

inline float64x2_t mul_i(float64x2_t v) {
    const float64x2_t sgn = {-1.0, 1.0};
    return vmulq_f64(vextq_f64(v, v, 1), sgn);
}

inline float64x2_t mul_c(float64x2_t v, float64x2_t vr, float64x2_t vi) {
    return vfmaq_f64(vmulq_f64(v, vr), vextq_f64(v, v, 1), vi);
}

inline void h_q0(double* __restrict__ ptr, size_t dim) {
    const float64x2_t c = vdupq_n_f64(INV_SQRT2);
    size_t base = 0;
    for (; base + 4 <= dim; base += 4) {
        const size_t k = 2 * base;
        float64x2_t a0 = vld1q_f64(ptr + k);
        float64x2_t b0 = vld1q_f64(ptr + k + 2);
        float64x2_t a1 = vld1q_f64(ptr + k + 4);
        float64x2_t b1 = vld1q_f64(ptr + k + 6);
        vst1q_f64(ptr + k,     vmulq_f64(vaddq_f64(a0, b0), c));
        vst1q_f64(ptr + k + 2, vmulq_f64(vsubq_f64(a0, b0), c));
        vst1q_f64(ptr + k + 4, vmulq_f64(vaddq_f64(a1, b1), c));
        vst1q_f64(ptr + k + 6, vmulq_f64(vsubq_f64(a1, b1), c));
    }
    for (; base < dim; base += 2) {
        const size_t k = 2 * base;
        float64x2_t a = vld1q_f64(ptr + k);
        float64x2_t b = vld1q_f64(ptr + k + 2);
        vst1q_f64(ptr + k,     vmulq_f64(vaddq_f64(a, b), c));
        vst1q_f64(ptr + k + 2, vmulq_f64(vsubq_f64(a, b), c));
    }
}

inline void hs_q0(double* __restrict__ ptr, size_t dim) {
    const float64x2_t c = vdupq_n_f64(INV_SQRT2);
    size_t base = 0;
    for (; base + 4 <= dim; base += 4) {
        const size_t k = 2 * base;
        float64x2_t a0 = vld1q_f64(ptr + k);
        float64x2_t b0 = mul_i(vld1q_f64(ptr + k + 2));
        float64x2_t a1 = vld1q_f64(ptr + k + 4);
        float64x2_t b1 = mul_i(vld1q_f64(ptr + k + 6));
        vst1q_f64(ptr + k,     vmulq_f64(vaddq_f64(a0, b0), c));
        vst1q_f64(ptr + k + 2, vmulq_f64(vsubq_f64(a0, b0), c));
        vst1q_f64(ptr + k + 4, vmulq_f64(vaddq_f64(a1, b1), c));
        vst1q_f64(ptr + k + 6, vmulq_f64(vsubq_f64(a1, b1), c));
    }
    for (; base < dim; base += 2) {
        const size_t k = 2 * base;
        float64x2_t a = vld1q_f64(ptr + k);
        float64x2_t b = mul_i(vld1q_f64(ptr + k + 2));
        vst1q_f64(ptr + k,     vmulq_f64(vaddq_f64(a, b), c));
        vst1q_f64(ptr + k + 2, vmulq_f64(vsubq_f64(a, b), c));
    }
}

inline void h_range(double* __restrict__ p0, double* __restrict__ p1, size_t n) {
    const float64x2_t c = vdupq_n_f64(INV_SQRT2);
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        float64x2_t a0 = vld1q_f64(p0 + k);
        float64x2_t b0 = vld1q_f64(p1 + k);
        float64x2_t a1 = vld1q_f64(p0 + k + 2);
        float64x2_t b1 = vld1q_f64(p1 + k + 2);
        vst1q_f64(p0 + k,     vmulq_f64(vaddq_f64(a0, b0), c));
        vst1q_f64(p1 + k,     vmulq_f64(vsubq_f64(a0, b0), c));
        vst1q_f64(p0 + k + 2, vmulq_f64(vaddq_f64(a1, b1), c));
        vst1q_f64(p1 + k + 2, vmulq_f64(vsubq_f64(a1, b1), c));
    }
    for (; j < n; ++j) {
        const size_t k = 2 * j;
        float64x2_t a = vld1q_f64(p0 + k);
        float64x2_t b = vld1q_f64(p1 + k);
        vst1q_f64(p0 + k, vmulq_f64(vaddq_f64(a, b), c));
        vst1q_f64(p1 + k, vmulq_f64(vsubq_f64(a, b), c));
    }
}

inline void hs_range(double* __restrict__ p0, double* __restrict__ p1, size_t n) {
    const float64x2_t c = vdupq_n_f64(INV_SQRT2);
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        float64x2_t a0 = vld1q_f64(p0 + k);
        float64x2_t b0 = mul_i(vld1q_f64(p1 + k));
        float64x2_t a1 = vld1q_f64(p0 + k + 2);
        float64x2_t b1 = mul_i(vld1q_f64(p1 + k + 2));
        vst1q_f64(p0 + k,     vmulq_f64(vaddq_f64(a0, b0), c));
        vst1q_f64(p1 + k,     vmulq_f64(vsubq_f64(a0, b0), c));
        vst1q_f64(p0 + k + 2, vmulq_f64(vaddq_f64(a1, b1), c));
        vst1q_f64(p1 + k + 2, vmulq_f64(vsubq_f64(a1, b1), c));
    }
    for (; j < n; ++j) {
        const size_t k = 2 * j;
        float64x2_t a = vld1q_f64(p0 + k);
        float64x2_t b = mul_i(vld1q_f64(p1 + k));
        vst1q_f64(p0 + k, vmulq_f64(vaddq_f64(a, b), c));
        vst1q_f64(p1 + k, vmulq_f64(vsubq_f64(a, b), c));
    }
}

inline void butterfly2_range(double* __restrict__ p00, double* __restrict__ p01,
                             double* __restrict__ p10, double* __restrict__ p11,
                             size_t n, bool p_hs, bool q_hs) {
    const float64x2_t half = vdupq_n_f64(0.5);
    for (size_t j = 0; j < n; ++j) {
        const size_t k = 2 * j;
        float64x2_t a = vld1q_f64(p00 + k);
        float64x2_t b = vld1q_f64(p01 + k);
        float64x2_t c = vld1q_f64(p10 + k);
        float64x2_t d = vld1q_f64(p11 + k);
        if (p_hs) { b = mul_i(b); d = mul_i(d); }
        float64x2_t u0 = vaddq_f64(a, b);
        float64x2_t u1 = vsubq_f64(a, b);
        float64x2_t u2 = vaddq_f64(c, d);
        float64x2_t u3 = vsubq_f64(c, d);
        if (q_hs) { u2 = mul_i(u2); u3 = mul_i(u3); }
        vst1q_f64(p00 + k, vmulq_f64(vaddq_f64(u0, u2), half));
        vst1q_f64(p01 + k, vmulq_f64(vaddq_f64(u1, u3), half));
        vst1q_f64(p10 + k, vmulq_f64(vsubq_f64(u0, u2), half));
        vst1q_f64(p11 + k, vmulq_f64(vsubq_f64(u1, u3), half));
    }
}

inline void phase_range(double* __restrict__ p, size_t n, double pr, double pi) {
    const float64x2_t vr = vdupq_n_f64(pr);
    const float64x2_t vi = {-pi, pi};
    for (size_t j = 0; j < n; ++j) {
        const size_t k = 2 * j;
        vst1q_f64(p + k, mul_c(vld1q_f64(p + k), vr, vi));
    }
}

inline void s_range(double* __restrict__ p, size_t n) {
    for (size_t j = 0; j < n; ++j) {
        const size_t k = 2 * j;
        vst1q_f64(p + k, mul_i(vld1q_f64(p + k)));
    }
}

inline void cscale_copy(const double* __restrict__ src, double* __restrict__ dst,
                        size_t n, double fr, double fi) {
    if (fi == 0.0) {
        const float64x2_t vf = vdupq_n_f64(fr);
        size_t j = 0;
        for (; j + 2 <= n; j += 2) {
            const size_t k = 2 * j;
            vst1q_f64(dst + k,     vmulq_f64(vld1q_f64(src + k), vf));
            vst1q_f64(dst + k + 2, vmulq_f64(vld1q_f64(src + k + 2), vf));
        }
        for (; j < n; ++j) {
            const size_t k = 2 * j;
            vst1q_f64(dst + k, vmulq_f64(vld1q_f64(src + k), vf));
        }
        return;
    }
    const float64x2_t vr = vdupq_n_f64(fr);
    const float64x2_t vi = {-fi, fi};
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        vst1q_f64(dst + k,     mul_c(vld1q_f64(src + k), vr, vi));
        vst1q_f64(dst + k + 2, mul_c(vld1q_f64(src + k + 2), vr, vi));
    }
    for (; j < n; ++j) {
        const size_t k = 2 * j;
        vst1q_f64(dst + k, mul_c(vld1q_f64(src + k), vr, vi));
    }
}

inline void scale_range(double* __restrict__ p, size_t n, double inv) {
    const float64x2_t vf = vdupq_n_f64(inv);
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        vst1q_f64(p + k,     vmulq_f64(vld1q_f64(p + k), vf));
        vst1q_f64(p + k + 2, vmulq_f64(vld1q_f64(p + k + 2), vf));
    }
    for (; j < n; ++j) {
        const size_t k = 2 * j;
        vst1q_f64(p + k, vmulq_f64(vld1q_f64(p + k), vf));
    }
}

inline void scale_copy(const double* __restrict__ src, double* __restrict__ dst,
                       size_t n, double inv) {
    const float64x2_t vf = vdupq_n_f64(inv);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const size_t k = 2 * j;
        vst1q_f64(dst + k,     vmulq_f64(vld1q_f64(src + k), vf));
        vst1q_f64(dst + k + 2, vmulq_f64(vld1q_f64(src + k + 2), vf));
        vst1q_f64(dst + k + 4, vmulq_f64(vld1q_f64(src + k + 4), vf));
        vst1q_f64(dst + k + 6, vmulq_f64(vld1q_f64(src + k + 6), vf));
    }
    for (; j < n; ++j) {
        const size_t k = 2 * j;
        vst1q_f64(dst + k, vmulq_f64(vld1q_f64(src + k), vf));
    }
}

inline void zero_range(double* __restrict__ p, size_t n) {
    const float64x2_t z = vdupq_n_f64(0.0);
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        vst1q_f64(p + k, z);
        vst1q_f64(p + k + 2, z);
    }
    for (; j < n; ++j) vst1q_f64(p + 2 * j, z);
}

inline double sum_norm_sq(const double* __restrict__ p, size_t n) {
    float64x2_t a0 = vdupq_n_f64(0.0);
    float64x2_t a1 = vdupq_n_f64(0.0);
    float64x2_t a2 = vdupq_n_f64(0.0);
    float64x2_t a3 = vdupq_n_f64(0.0);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const size_t k = 2 * j;
        float64x2_t v0 = vld1q_f64(p + k);
        float64x2_t v1 = vld1q_f64(p + k + 2);
        float64x2_t v2 = vld1q_f64(p + k + 4);
        float64x2_t v3 = vld1q_f64(p + k + 6);
        a0 = vfmaq_f64(a0, v0, v0);
        a1 = vfmaq_f64(a1, v1, v1);
        a2 = vfmaq_f64(a2, v2, v2);
        a3 = vfmaq_f64(a3, v3, v3);
    }
    for (; j < n; ++j) {
        float64x2_t v = vld1q_f64(p + 2 * j);
        a0 = vfmaq_f64(a0, v, v);
    }
    float64x2_t s = vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3));
    return vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
}

}  // namespace neon
#endif  // PBC_SV_NEON

// ---------- x86-64 AVX2+FMA kernels ----------
#if defined(PBC_SV_AVX2_DIRECT) || defined(PBC_SV_AVX2_RUNTIME)
#if defined(PBC_SV_AVX2_RUNTIME)
#  define PBC_AVX2_FN __attribute__((target("avx2,fma")))
#else
#  define PBC_AVX2_FN
#endif

namespace avx2 {

PBC_AVX2_FN inline __m256d mul_i(__m256d v) {
    __m256d sw = _mm256_permute_pd(v, 0x5);
    const __m256d sgn = _mm256_set_pd(1.0, -1.0, 1.0, -1.0);
    return _mm256_mul_pd(sw, sgn);
}

PBC_AVX2_FN inline void h_q0(double* __restrict__ ptr, size_t dim) {
    const __m256d c = _mm256_set1_pd(INV_SQRT2);
    size_t base = 0;
    for (; base + 2 <= dim; base += 2) {
        const size_t k = 2 * base;
        __m256d v = _mm256_loadu_pd(ptr + k);                // [a0r,a0i,b0r,b0i]
        __m256d a = _mm256_permute2f128_pd(v, v, 0x00);      // [a0, a0]
        __m256d b = _mm256_permute2f128_pd(v, v, 0x11);      // [b0, b0]
        const __m256d sgn = _mm256_set_pd(-1.0, -1.0, 1.0, 1.0);
        __m256d r = _mm256_mul_pd(_mm256_fmadd_pd(b, sgn, a), c);
        _mm256_storeu_pd(ptr + k, r);
    }
    if (base < dim) scalar::h_q0(ptr + 2 * base, dim - base);
}

PBC_AVX2_FN inline void hs_q0(double* __restrict__ ptr, size_t dim) {
    const __m256d c = _mm256_set1_pd(INV_SQRT2);
    size_t base = 0;
    for (; base + 2 <= dim; base += 2) {
        const size_t k = 2 * base;
        __m256d v = _mm256_loadu_pd(ptr + k);
        __m256d a = _mm256_permute2f128_pd(v, v, 0x00);
        __m256d b = mul_i(_mm256_permute2f128_pd(v, v, 0x11));
        const __m256d sgn = _mm256_set_pd(-1.0, -1.0, 1.0, 1.0);
        __m256d r = _mm256_mul_pd(_mm256_fmadd_pd(b, sgn, a), c);
        _mm256_storeu_pd(ptr + k, r);
    }
    if (base < dim) scalar::hs_q0(ptr + 2 * base, dim - base);
}

PBC_AVX2_FN inline void h_range(double* __restrict__ p0, double* __restrict__ p1, size_t n) {
    const __m256d c = _mm256_set1_pd(INV_SQRT2);
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        __m256d a = _mm256_loadu_pd(p0 + k);
        __m256d b = _mm256_loadu_pd(p1 + k);
        _mm256_storeu_pd(p0 + k, _mm256_mul_pd(_mm256_add_pd(a, b), c));
        _mm256_storeu_pd(p1 + k, _mm256_mul_pd(_mm256_sub_pd(a, b), c));
    }
    if (j < n) scalar::h_range(p0 + 2 * j, p1 + 2 * j, n - j);
}

PBC_AVX2_FN inline void hs_range(double* __restrict__ p0, double* __restrict__ p1, size_t n) {
    const __m256d c = _mm256_set1_pd(INV_SQRT2);
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        __m256d a = _mm256_loadu_pd(p0 + k);
        __m256d b = mul_i(_mm256_loadu_pd(p1 + k));
        _mm256_storeu_pd(p0 + k, _mm256_mul_pd(_mm256_add_pd(a, b), c));
        _mm256_storeu_pd(p1 + k, _mm256_mul_pd(_mm256_sub_pd(a, b), c));
    }
    if (j < n) scalar::hs_range(p0 + 2 * j, p1 + 2 * j, n - j);
}

PBC_AVX2_FN inline void butterfly2_range(double* __restrict__ p00, double* __restrict__ p01,
                                         double* __restrict__ p10, double* __restrict__ p11,
                                         size_t n, bool p_hs, bool q_hs) {
    const __m256d half = _mm256_set1_pd(0.5);
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        __m256d a = _mm256_loadu_pd(p00 + k);
        __m256d b = _mm256_loadu_pd(p01 + k);
        __m256d c = _mm256_loadu_pd(p10 + k);
        __m256d d = _mm256_loadu_pd(p11 + k);
        if (p_hs) { b = mul_i(b); d = mul_i(d); }
        __m256d u0 = _mm256_add_pd(a, b);
        __m256d u1 = _mm256_sub_pd(a, b);
        __m256d u2 = _mm256_add_pd(c, d);
        __m256d u3 = _mm256_sub_pd(c, d);
        if (q_hs) { u2 = mul_i(u2); u3 = mul_i(u3); }
        _mm256_storeu_pd(p00 + k, _mm256_mul_pd(_mm256_add_pd(u0, u2), half));
        _mm256_storeu_pd(p01 + k, _mm256_mul_pd(_mm256_add_pd(u1, u3), half));
        _mm256_storeu_pd(p10 + k, _mm256_mul_pd(_mm256_sub_pd(u0, u2), half));
        _mm256_storeu_pd(p11 + k, _mm256_mul_pd(_mm256_sub_pd(u1, u3), half));
    }
    if (j < n) scalar::butterfly2_range(p00 + 2 * j, p01 + 2 * j, p10 + 2 * j, p11 + 2 * j, n - j, p_hs, q_hs);
}

PBC_AVX2_FN inline void phase_range(double* __restrict__ p, size_t n, double pr, double pi) {
    const __m256d vr = _mm256_set1_pd(pr);
    const __m256d vi = _mm256_set_pd(pi, -pi, pi, -pi);
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        __m256d v = _mm256_loadu_pd(p + k);
        __m256d sw = _mm256_permute_pd(v, 0x5);
        _mm256_storeu_pd(p + k, _mm256_fmadd_pd(sw, vi, _mm256_mul_pd(v, vr)));
    }
    if (j < n) scalar::phase_range(p + 2 * j, n - j, pr, pi);
}

PBC_AVX2_FN inline void s_range(double* __restrict__ p, size_t n) {
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        _mm256_storeu_pd(p + k, mul_i(_mm256_loadu_pd(p + k)));
    }
    if (j < n) scalar::s_range(p + 2 * j, n - j);
}

PBC_AVX2_FN inline void cscale_copy(const double* __restrict__ src, double* __restrict__ dst,
                                    size_t n, double fr, double fi) {
    if (fi == 0.0) {
        const __m256d vf = _mm256_set1_pd(fr);
        size_t j = 0;
        for (; j + 2 <= n; j += 2) {
            const size_t k = 2 * j;
            _mm256_storeu_pd(dst + k, _mm256_mul_pd(_mm256_loadu_pd(src + k), vf));
        }
        if (j < n) scalar::cscale_copy(src + 2 * j, dst + 2 * j, n - j, fr, 0.0);
        return;
    }
    const __m256d vr = _mm256_set1_pd(fr);
    const __m256d vi = _mm256_set_pd(fi, -fi, fi, -fi);
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        __m256d v = _mm256_loadu_pd(src + k);
        __m256d sw = _mm256_permute_pd(v, 0x5);
        _mm256_storeu_pd(dst + k, _mm256_fmadd_pd(sw, vi, _mm256_mul_pd(v, vr)));
    }
    if (j < n) scalar::cscale_copy(src + 2 * j, dst + 2 * j, n - j, fr, fi);
}

PBC_AVX2_FN inline void scale_range(double* __restrict__ p, size_t n, double inv) {
    const __m256d vf = _mm256_set1_pd(inv);
    size_t j = 0;
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        _mm256_storeu_pd(p + k, _mm256_mul_pd(_mm256_loadu_pd(p + k), vf));
    }
    if (j < n) scalar::scale_range(p + 2 * j, n - j, inv);
}

PBC_AVX2_FN inline void scale_copy(const double* __restrict__ src, double* __restrict__ dst,
                                   size_t n, double inv) {
    const __m256d vf = _mm256_set1_pd(inv);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const size_t k = 2 * j;
        _mm256_storeu_pd(dst + k,     _mm256_mul_pd(_mm256_loadu_pd(src + k), vf));
        _mm256_storeu_pd(dst + k + 4, _mm256_mul_pd(_mm256_loadu_pd(src + k + 4), vf));
    }
    for (; j + 2 <= n; j += 2) {
        const size_t k = 2 * j;
        _mm256_storeu_pd(dst + k, _mm256_mul_pd(_mm256_loadu_pd(src + k), vf));
    }
    if (j < n) scalar::scale_copy(src + 2 * j, dst + 2 * j, n - j, inv);
}

PBC_AVX2_FN inline void zero_range(double* __restrict__ p, size_t n) {
    const __m256d z = _mm256_setzero_pd();
    size_t j = 0;
    for (; j + 2 <= n; j += 2) _mm256_storeu_pd(p + 2 * j, z);
    if (j < n) scalar::zero_range(p + 2 * j, n - j);
}

PBC_AVX2_FN inline double sum_norm_sq(const double* __restrict__ p, size_t n) {
    __m256d a0 = _mm256_setzero_pd();
    __m256d a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd();
    __m256d a3 = _mm256_setzero_pd();
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const size_t k = 2 * j;
        __m256d v0 = _mm256_loadu_pd(p + k);
        __m256d v1 = _mm256_loadu_pd(p + k + 4);
        __m256d v2 = _mm256_loadu_pd(p + k + 8);
        __m256d v3 = _mm256_loadu_pd(p + k + 12);
        a0 = _mm256_fmadd_pd(v0, v0, a0);
        a1 = _mm256_fmadd_pd(v1, v1, a1);
        a2 = _mm256_fmadd_pd(v2, v2, a2);
        a3 = _mm256_fmadd_pd(v3, v3, a3);
    }
    for (; j + 2 <= n; j += 2) {
        __m256d v = _mm256_loadu_pd(p + 2 * j);
        a0 = _mm256_fmadd_pd(v, v, a0);
    }
    __m256d s = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3));
    alignas(32) double buf[4];
    _mm256_store_pd(buf, s);
    double sum = (buf[0] + buf[1]) + (buf[2] + buf[3]);
    if (j < n) sum += scalar::sum_norm_sq(p + 2 * j, n - j);
    return sum;
}

}  // namespace avx2
#endif  // PBC_SV_AVX2_*

// ---------- Dispatch helpers ----------
#if defined(PBC_SV_AVX2_RUNTIME)
inline bool cpu_has_avx2_fma() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}
#endif

inline void k_h_q0(double* p, size_t dim) {
#if defined(PBC_SV_NEON)
    neon::h_q0(p, dim);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::h_q0(p, dim);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::h_q0(p, dim);
    else scalar::h_q0(p, dim);
#else
    scalar::h_q0(p, dim);
#endif
}

inline void k_hs_q0(double* p, size_t dim) {
#if defined(PBC_SV_NEON)
    neon::hs_q0(p, dim);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::hs_q0(p, dim);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::hs_q0(p, dim);
    else scalar::hs_q0(p, dim);
#else
    scalar::hs_q0(p, dim);
#endif
}

inline void k_h_range(double* p0, double* p1, size_t n) {
#if defined(PBC_SV_NEON)
    neon::h_range(p0, p1, n);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::h_range(p0, p1, n);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::h_range(p0, p1, n);
    else scalar::h_range(p0, p1, n);
#else
    scalar::h_range(p0, p1, n);
#endif
}

inline void k_hs_range(double* p0, double* p1, size_t n) {
#if defined(PBC_SV_NEON)
    neon::hs_range(p0, p1, n);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::hs_range(p0, p1, n);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::hs_range(p0, p1, n);
    else scalar::hs_range(p0, p1, n);
#else
    scalar::hs_range(p0, p1, n);
#endif
}

inline void k_butterfly2_range(double* p00, double* p01, double* p10, double* p11,
                               size_t n, bool p_hs, bool q_hs) {
#if defined(PBC_SV_NEON)
    neon::butterfly2_range(p00, p01, p10, p11, n, p_hs, q_hs);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::butterfly2_range(p00, p01, p10, p11, n, p_hs, q_hs);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::butterfly2_range(p00, p01, p10, p11, n, p_hs, q_hs);
    else scalar::butterfly2_range(p00, p01, p10, p11, n, p_hs, q_hs);
#else
    scalar::butterfly2_range(p00, p01, p10, p11, n, p_hs, q_hs);
#endif
}

inline void k_phase_range(double* p, size_t n, double pr, double pi) {
#if defined(PBC_SV_NEON)
    neon::phase_range(p, n, pr, pi);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::phase_range(p, n, pr, pi);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::phase_range(p, n, pr, pi);
    else scalar::phase_range(p, n, pr, pi);
#else
    scalar::phase_range(p, n, pr, pi);
#endif
}

inline void k_s_range(double* p, size_t n) {
#if defined(PBC_SV_NEON)
    neon::s_range(p, n);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::s_range(p, n);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::s_range(p, n);
    else scalar::s_range(p, n);
#else
    scalar::s_range(p, n);
#endif
}

inline void k_cscale_copy(const double* src, double* dst, size_t n, double fr, double fi) {
#if defined(PBC_SV_NEON)
    neon::cscale_copy(src, dst, n, fr, fi);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::cscale_copy(src, dst, n, fr, fi);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::cscale_copy(src, dst, n, fr, fi);
    else scalar::cscale_copy(src, dst, n, fr, fi);
#else
    scalar::cscale_copy(src, dst, n, fr, fi);
#endif
}

inline void k_scale_range(double* p, size_t n, double inv) {
#if defined(PBC_SV_NEON)
    neon::scale_range(p, n, inv);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::scale_range(p, n, inv);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::scale_range(p, n, inv);
    else scalar::scale_range(p, n, inv);
#else
    scalar::scale_range(p, n, inv);
#endif
}

inline void k_scale_copy(const double* src, double* dst, size_t n, double inv) {
#if defined(PBC_SV_NEON)
    neon::scale_copy(src, dst, n, inv);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::scale_copy(src, dst, n, inv);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::scale_copy(src, dst, n, inv);
    else scalar::scale_copy(src, dst, n, inv);
#else
    scalar::scale_copy(src, dst, n, inv);
#endif
}

inline void k_zero_range(double* p, size_t n) {
#if defined(PBC_SV_NEON)
    neon::zero_range(p, n);
#elif defined(PBC_SV_AVX2_DIRECT)
    avx2::zero_range(p, n);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) avx2::zero_range(p, n);
    else scalar::zero_range(p, n);
#else
    scalar::zero_range(p, n);
#endif
}

inline double k_sum_norm_sq(const double* p, size_t n) {
#if defined(PBC_SV_NEON)
    return neon::sum_norm_sq(p, n);
#elif defined(PBC_SV_AVX2_DIRECT)
    return avx2::sum_norm_sq(p, n);
#elif defined(PBC_SV_AVX2_RUNTIME)
    if (cpu_has_avx2_fma()) return avx2::sum_norm_sq(p, n);
    return scalar::sum_norm_sq(p, n);
#else
    return scalar::sum_norm_sq(p, n);
#endif
}

inline void apply_single_gate_1q(double* base_ptr, size_t dim, int q, bool is_hs) {
    if (q == 0) {
        if (is_hs) k_hs_q0(base_ptr, dim);
        else       k_h_q0(base_ptr, dim);
        return;
    }
    const size_t step = size_t(1) << q;
    const size_t stride = step << 1;
    if (is_hs) {
        for (size_t base = 0; base < dim; base += stride)
            k_hs_range(base_ptr + 2 * base, base_ptr + 2 * (base + step), step);
    } else {
        for (size_t base = 0; base < dim; base += stride)
            k_h_range(base_ptr + 2 * base, base_ptr + 2 * (base + step), step);
    }
}

inline void apply_low_tile(double* tile, size_t tile_dim, uint64_t lo_x, uint64_t lo_y) {
    uint64_t m = lo_x | lo_y;
    while (m) {
        const int q = __builtin_ctzll(m);
        m &= m - 1ULL;
        apply_single_gate_1q(tile, tile_dim, q, ((lo_y >> q) & 1ULL) != 0);
    }
}

inline void apply_l2_tile(double* tile, size_t tile_dim, uint64_t l2_x, uint64_t l2_y) {
    const uint64_t lo_x = l2_x & (TILE_DIM - 1);
    const uint64_t lo_y = l2_y & (TILE_DIM - 1);
    if (lo_x | lo_y) {
        const size_t l1_dim = std::min(tile_dim, TILE_DIM);
        for (size_t off = 0; off < tile_dim; off += l1_dim)
            apply_low_tile(tile + 2 * off, l1_dim, lo_x, lo_y);
    }
    uint64_t mid = (l2_x | l2_y) & ~(TILE_DIM - 1);
    while (mid) {
        const int q = __builtin_ctzll(mid);
        mid &= mid - 1ULL;
        apply_single_gate_1q(tile, tile_dim, q, ((l2_y >> q) & 1ULL) != 0);
    }
}

// Branchless 4-element helpers for b0 < 2 (lo2 = mask & 3 in {1, 2, 3}).
inline double norm_sq_1(const double* p) { return p[0] * p[0] + p[1] * p[1]; }

template <int LO2>
inline double slice_parity0_lo2(const double* dptr, size_t base_idx, size_t len, uint64_t mask) {
    const uint64_t mask_hi = mask & ~uint64_t(3);
    double s0 = 0.0, s1 = 0.0;
    size_t j = 0;
    for (; j + 4 <= len; j += 4) {
        const uint64_t p = static_cast<uint64_t>(
            __builtin_parityll((base_idx + j) & mask_hi));
        const double* q = dptr + 2 * j;
        if constexpr (LO2 == 1) {       // parities: 0,1,0,1
            const size_t o = static_cast<size_t>(p) * 2;
            s0 += q[o] * q[o] + q[o + 1] * q[o + 1];
            s1 += q[o + 4] * q[o + 4] + q[o + 5] * q[o + 5];
        } else if constexpr (LO2 == 2) { // parities: 0,0,1,1
            const size_t o = static_cast<size_t>(p) * 4;
            s0 += q[o] * q[o] + q[o + 1] * q[o + 1];
            s1 += q[o + 2] * q[o + 2] + q[o + 3] * q[o + 3];
        } else {                         // LO2 == 3 -> parities: 0,1,1,0
            if (p == 0) {
                s0 += q[0] * q[0] + q[1] * q[1];
                s1 += q[6] * q[6] + q[7] * q[7];
            } else {
                s0 += q[2] * q[2] + q[3] * q[3];
                s1 += q[4] * q[4] + q[5] * q[5];
            }
        }
    }
    double sum = s0 + s1;
    for (; j < len; ++j) {
        if (__builtin_parityll((base_idx + j) & mask) == 0)
            sum += norm_sq_1(dptr + 2 * j);
    }
    return sum;
}

inline double slice_parity0_prob(const double* dptr, size_t len, size_t base_idx, uint64_t mask) {
    const uint64_t mask_lo = mask & (len - 1);
    const uint64_t par_hi = static_cast<uint64_t>(
        __builtin_parityll(static_cast<uint64_t>(base_idx) & (mask & ~(len - 1))));
    if (mask_lo == 0) {
        return par_hi == 0 ? k_sum_norm_sq(dptr, len) : 0.0;
    }
    const int b0 = __builtin_ctzll(mask_lo);
    if (b0 >= 2) {
        const size_t blk = size_t(1) << b0;
        double acc = 0.0;
        for (size_t j = 0; j < len; j += blk) {
            const uint64_t par = par_hi ^ static_cast<uint64_t>(
                __builtin_parityll(static_cast<uint64_t>(j) & mask_lo));
            if (par == 0) acc += k_sum_norm_sq(dptr + 2 * j, std::min(blk, len - j));
        }
        return acc;
    }
    const int lo2 = static_cast<int>(mask_lo & 3ULL);
    if (lo2 == 1) return slice_parity0_lo2<1>(dptr, base_idx, len, mask);
    if (lo2 == 2) return slice_parity0_lo2<2>(dptr, base_idx, len, mask);
    return slice_parity0_lo2<3>(dptr, base_idx, len, mask);
}

template <int LO2>
inline void slice_diag_inplace_lo2(double* dptr, size_t base_idx, size_t len, uint64_t mask,
                                   double c0r, double c0i, double c1r, double c1i) {
    const uint64_t mask_hi = mask & ~uint64_t(3);
    auto apply1 = [](double* p, double fr, double fi) {
        const double r = p[0], i = p[1];
        p[0] = r * fr - i * fi;
        p[1] = r * fi + i * fr;
    };
    size_t j = 0;
    for (; j + 4 <= len; j += 4) {
        const uint64_t p = static_cast<uint64_t>(
            __builtin_parityll((base_idx + j) & mask_hi));
        double* q = dptr + 2 * j;
        const double ar = p ? c1r : c0r, ai = p ? c1i : c0i;
        const double br = p ? c0r : c1r, bi = p ? c0i : c1i;
        if constexpr (LO2 == 1) {        // 0,1,0,1
            apply1(q, ar, ai); apply1(q + 2, br, bi); apply1(q + 4, ar, ai); apply1(q + 6, br, bi);
        } else if constexpr (LO2 == 2) { // 0,0,1,1
            apply1(q, ar, ai); apply1(q + 2, ar, ai); apply1(q + 4, br, bi); apply1(q + 6, br, bi);
        } else {                         // 0,1,1,0
            apply1(q, ar, ai); apply1(q + 2, br, bi); apply1(q + 4, br, bi); apply1(q + 6, ar, ai);
        }
    }
    for (; j < len; ++j) {
        const int par = __builtin_parityll((base_idx + j) & mask);
        apply1(dptr + 2 * j, par ? c1r : c0r, par ? c1i : c0i);
    }
}

template <int LO2>
inline double slice_fused_prob0_lo2(const double* p0, const double* p1,
                                    size_t base, size_t j0, size_t j1, uint64_t other_lo) {
    const uint64_t other_hi = other_lo & ~uint64_t(3);
    const uint64_t par_hi = static_cast<uint64_t>(__builtin_parityll(base & other_hi));
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t j = j0;
    for (; j + 4 <= j1; j += 4) {
        const uint64_t p = par_hi ^ static_cast<uint64_t>(__builtin_parityll(j & other_hi));
        const double* q0 = p ? (p1 + 2 * j) : (p0 + 2 * j);
        const double* q1 = p ? (p0 + 2 * j) : (p1 + 2 * j);
        if constexpr (LO2 == 1) {        // parities: 0,1,0,1
            s0 += norm_sq_1(q0);
            s1 += norm_sq_1(q1 + 2);
            s2 += norm_sq_1(q0 + 4);
            s3 += norm_sq_1(q1 + 6);
        } else if constexpr (LO2 == 2) { // parities: 0,0,1,1
            s0 += norm_sq_1(q0);
            s1 += norm_sq_1(q0 + 2);
            s2 += norm_sq_1(q1 + 4);
            s3 += norm_sq_1(q1 + 6);
        } else {                         // 0,1,1,0
            s0 += norm_sq_1(q0);
            s1 += norm_sq_1(q1 + 2);
            s2 += norm_sq_1(q1 + 4);
            s3 += norm_sq_1(q0 + 6);
        }
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; j < j1; ++j) {
        const uint64_t par = par_hi ^ static_cast<uint64_t>(__builtin_parityll(j & other_lo));
        sum += norm_sq_1((par ? p1 : p0) + 2 * j);
    }
    return sum;
}

template <int LO2>
inline void slice_fused_shrink_lo2(const double* p0, const double* p1, double* od,
                                   uint64_t par_hi, size_t j0, size_t j1,
                                   uint64_t other_lo, double inv) {
    const uint64_t other_hi = other_lo & ~uint64_t(3);
    size_t j = j0;
    for (; j + 4 <= j1; j += 4) {
        const uint64_t p = par_hi ^ static_cast<uint64_t>(__builtin_parityll(j & other_hi));
        const double* q0 = p ? (p1 + 2 * j) : (p0 + 2 * j);
        const double* q1 = p ? (p0 + 2 * j) : (p1 + 2 * j);
        double* dst = od + 2 * j;
        if constexpr (LO2 == 1) {        // 0,1,0,1
            dst[0] = q0[0] * inv; dst[1] = q0[1] * inv;
            dst[2] = q1[2] * inv; dst[3] = q1[3] * inv;
            dst[4] = q0[4] * inv; dst[5] = q0[5] * inv;
            dst[6] = q1[6] * inv; dst[7] = q1[7] * inv;
        } else if constexpr (LO2 == 2) { // 0,0,1,1
            dst[0] = q0[0] * inv; dst[1] = q0[1] * inv;
            dst[2] = q0[2] * inv; dst[3] = q0[3] * inv;
            dst[4] = q1[4] * inv; dst[5] = q1[5] * inv;
            dst[6] = q1[6] * inv; dst[7] = q1[7] * inv;
        } else {                         // 0,1,1,0
            dst[0] = q0[0] * inv; dst[1] = q0[1] * inv;
            dst[2] = q1[2] * inv; dst[3] = q1[3] * inv;
            dst[4] = q1[4] * inv; dst[5] = q1[5] * inv;
            dst[6] = q0[6] * inv; dst[7] = q0[7] * inv;
        }
    }
    for (; j < j1; ++j) {
        const uint64_t par = par_hi ^ static_cast<uint64_t>(__builtin_parityll(j & other_lo));
        const double* q = (par ? p1 : p0) + 2 * j;
        od[2 * j]     = q[0] * inv;
        od[2 * j + 1] = q[1] * inv;
    }
}

}  // namespace

// ---------- Public ISA query & fused kernels ----------

const char* sv_simd_isa_name() {
#if defined(PBC_SV_NEON)
    return "neon";
#elif defined(PBC_SV_AVX2_DIRECT)
    return "avx2-fma";
#elif defined(PBC_SV_AVX2_RUNTIME)
    return cpu_has_avx2_fma() ? "avx2-fma" : "scalar";
#else
    return "scalar";
#endif
}

void sv_tensor_magic_block(const Statevector::Complex* src, size_t old_dim,
                           const Statevector::Complex* blk_amps, size_t bdim,
                           Statevector::Complex* dst, int sv_threads) {
    const double* sptr = reinterpret_cast<const double*>(src);
    double* dptr = reinterpret_cast<double*>(dst);
    const size_t total_dim = old_dim * bdim;
    const int nt = clamp_sv_threads(sv_threads, total_dim);
    if (nt <= 1 || old_dim < 2048) {
        for (size_t b = 0; b < bdim; ++b) {
            k_cscale_copy(sptr, dptr + 2 * b * old_dim, old_dim,
                          blk_amps[b].real(), blk_amps[b].imag());
        }
        return;
    }
    sv_pool().run(nt, [&](int tid, int n) {
        const size_t chunk = 1024;
        const size_t n_chunks = (old_dim + chunk - 1) / chunk;
        const size_t begin = (n_chunks * tid) / n;
        const size_t end = (n_chunks * (tid + 1)) / n;
        for (size_t c = begin; c < end; ++c) {
            const size_t off = c * chunk;
            const size_t len = std::min(chunk, old_dim - off);
            for (size_t b = 0; b < bdim; ++b) {
                k_cscale_copy(sptr + 2 * off, dptr + 2 * (b * old_dim + off), len,
                              blk_amps[b].real(), blk_amps[b].imag());
            }
        }
    });
}

void sv_apply_h_hs_masks(Statevector::Complex* ptr, size_t dim,
                         uint64_t x_mask, uint64_t y_mask, int sv_threads) {
    uint64_t all_mask = x_mask | y_mask;
    if (all_mask == 0 || dim == 0) return;

    double* dptr = reinterpret_cast<double*>(ptr);
    const int nt = clamp_sv_threads(sv_threads, dim);

    // 1. Two-level L1/L2 cache-blocked tiling for bits 0..L2_BITS-1 (128 KB tiles).
    const uint64_t l2_all = all_mask & (L2_DIM - 1);
    if (l2_all) {
        const uint64_t l2_x = x_mask & (L2_DIM - 1);
        const uint64_t l2_y = y_mask & (L2_DIM - 1);
        const size_t tile_dim = std::min(dim, L2_DIM);
        const size_t n_tiles = dim / tile_dim;
        if (nt <= 1 || n_tiles < static_cast<size_t>(nt)) {
            for (size_t t = 0; t < n_tiles; ++t)
                apply_l2_tile(dptr + 2 * t * tile_dim, tile_dim, l2_x, l2_y);
        } else {
            sv_pool().run(nt, [&](int tid, int n) {
                const size_t t0 = (n_tiles * tid) / n;
                const size_t t1 = (n_tiles * (tid + 1)) / n;
                for (size_t t = t0; t < t1; ++t)
                    apply_l2_tile(dptr + 2 * t * tile_dim, tile_dim, l2_x, l2_y);
            });
        }
    }

    // 2. High qubits (>= L2_BITS): pair into cache-blocked 2-qubit 4-point butterflies.
    uint64_t hi_all = all_mask & ~(L2_DIM - 1);
    while (hi_all) {
        const int p = __builtin_ctzll(hi_all);
        hi_all &= hi_all - 1ULL;
        const bool p_hs = ((y_mask >> p) & 1ULL) != 0;

        if (hi_all) {
            const int q = __builtin_ctzll(hi_all);
            hi_all &= hi_all - 1ULL;
            const bool q_hs = ((y_mask >> q) & 1ULL) != 0;
            const size_t step_p = size_t(1) << p;
            const size_t step_q = size_t(1) << q;
            const size_t stride_p = step_p << 1;
            const size_t stride_q = step_q << 1;
            const size_t n_hi = dim / stride_q;
            const size_t n_mid = step_q / stride_p;
            const size_t n_jchunks = (step_p + HI_CHUNK - 1) / HI_CHUNK;
            const size_t total_blocks = n_hi * n_mid * n_jchunks;

            auto do_block = [&](size_t bidx) {
                const size_t jc = bidx % n_jchunks;
                const size_t tmp = bidx / n_jchunks;
                const size_t mi = tmp % n_mid;
                const size_t hi_i = tmp / n_mid;
                const size_t base = hi_i * stride_q + mi * stride_p + jc * HI_CHUNK;
                const size_t len = std::min(HI_CHUNK, step_p - jc * HI_CHUNK);
                k_butterfly2_range(dptr + 2 * base,
                                   dptr + 2 * (base + step_p),
                                   dptr + 2 * (base + step_q),
                                   dptr + 2 * (base + step_p + step_q),
                                   len, p_hs, q_hs);
            };

            if (nt <= 1 || total_blocks < static_cast<size_t>(nt)) {
                for (size_t b = 0; b < total_blocks; ++b) do_block(b);
            } else {
                sv_pool().run(nt, [&](int tid, int n) {
                    const size_t b0 = (total_blocks * tid) / n;
                    const size_t b1 = (total_blocks * (tid + 1)) / n;
                    for (size_t b = b0; b < b1; ++b) do_block(b);
                });
            }
        } else {
            const size_t step = size_t(1) << p;
            const size_t stride = step << 1;
            const size_t n_bases = dim / stride;
            const size_t n_jchunks = (step + HI_CHUNK - 1) / HI_CHUNK;
            const size_t total_blocks = n_bases * n_jchunks;
            auto do_block = [&](size_t bidx) {
                const size_t jc = bidx % n_jchunks;
                const size_t bi = bidx / n_jchunks;
                const size_t base = bi * stride + jc * HI_CHUNK;
                const size_t len = std::min(HI_CHUNK, step - jc * HI_CHUNK);
                double* p0 = dptr + 2 * base;
                double* p1 = dptr + 2 * (base + step);
                if (p_hs) k_hs_range(p0, p1, len);
                else      k_h_range(p0, p1, len);
            };
            if (nt <= 1 || total_blocks < static_cast<size_t>(nt)) {
                for (size_t b = 0; b < total_blocks; ++b) do_block(b);
            } else {
                sv_pool().run(nt, [&](int tid, int n) {
                    const size_t b0 = (total_blocks * tid) / n;
                    const size_t b1 = (total_blocks * (tid + 1)) / n;
                    for (size_t b = b0; b < b1; ++b) do_block(b);
                });
            }
        }
    }
}

double sv_fused_prob0(const Statevector::Complex* ptr, size_t dim,
                      int k, uint64_t other_mask, int sv_threads) {
    const double* dptr = reinterpret_cast<const double*>(ptr);
    const size_t step = size_t(1) << k;
    const size_t stride = step << 1;
    const uint64_t other_lo = other_mask & (static_cast<uint64_t>(step) - 1ULL);
    const int nt = clamp_sv_threads(sv_threads, dim);
    const size_t num_bases = dim / stride;

    auto slice_prob0 = [&](size_t base, size_t j0, size_t j1) -> double {
        const uint64_t par_hi = static_cast<uint64_t>(
            __builtin_parityll(static_cast<uint64_t>(base) & other_mask));
        if (other_lo == 0) {
            return k_sum_norm_sq(dptr + 2 * (base + j0 + (static_cast<size_t>(par_hi) << k)),
                                 j1 - j0);
        }
        const int b0 = __builtin_ctzll(other_lo);
        const size_t blk = size_t(1) << b0;
        if (b0 >= 2) {
            double acc = 0.0;
            for (size_t j = j0; j < j1; j += blk) {
                const uint64_t par = par_hi ^ static_cast<uint64_t>(
                    __builtin_parityll(static_cast<uint64_t>(j) & other_lo));
                const size_t len = std::min(blk, j1 - j);
                acc += k_sum_norm_sq(dptr + 2 * (base + j + (static_cast<size_t>(par) << k)), len);
            }
            return acc;
        }
        const double* p0 = dptr + 2 * (base + (static_cast<size_t>(par_hi) << k));
        const double* p1 = dptr + 2 * (base + (static_cast<size_t>(par_hi ^ 1ULL) << k));
        const int lo2 = static_cast<int>(other_lo & 3ULL);
        if (lo2 == 1) return slice_fused_prob0_lo2<1>(p0, p1, 0, j0, j1, other_lo);
        if (lo2 == 2) return slice_fused_prob0_lo2<2>(p0, p1, 0, j0, j1, other_lo);
        return slice_fused_prob0_lo2<3>(p0, p1, 0, j0, j1, other_lo);
    };

    if (nt <= 1) {
        double pk0 = 0.0;
        for (size_t base = 0; base < dim; base += stride)
            pk0 += slice_prob0(base, 0, step);
        return pk0;
    }

    std::vector<double> partial(nt, 0.0);
    if (num_bases >= static_cast<size_t>(nt)) {
        sv_pool().run(nt, [&](int tid, int n) {
            const size_t b0 = (num_bases * tid) / n;
            const size_t b1 = (num_bases * (tid + 1)) / n;
            double acc = 0.0;
            for (size_t bi = b0; bi < b1; ++bi)
                acc += slice_prob0(bi * stride, 0, step);
            partial[tid] = acc;
        });
    } else {
        const size_t align = (other_lo == 0) ? 1024 : std::max<size_t>(4, size_t(1) << __builtin_ctzll(other_lo));
        const size_t j_unit = std::max(size_t(1), std::min(step, align));
        const size_t n_units = (step + j_unit - 1) / j_unit;
        sv_pool().run(nt, [&](int tid, int n) {
            const size_t u0 = (n_units * tid) / n;
            const size_t u1 = (n_units * (tid + 1)) / n;
            const size_t j0 = u0 * j_unit;
            const size_t j1 = std::min(step, u1 * j_unit);
            double acc = 0.0;
            if (j0 < j1) {
                for (size_t base = 0; base < dim; base += stride)
                    acc += slice_prob0(base, j0, j1);
            }
            partial[tid] = acc;
        });
    }
    double pk0 = 0.0;
    for (double v : partial) pk0 += v;
    return pk0;
}

void sv_fused_shrink(const Statevector::Complex* ptr, size_t dim,
                     int k, uint64_t other_mask, uint64_t bit, double inv_norm,
                     Statevector::Complex* out, int sv_threads) {
    const double* dptr = reinterpret_cast<const double*>(ptr);
    double* dout = reinterpret_cast<double*>(out);
    const size_t step = size_t(1) << k;
    const size_t stride = step << 1;
    const uint64_t other_lo = other_mask & (static_cast<uint64_t>(step) - 1ULL);
    const int nt = clamp_sv_threads(sv_threads, dim);
    const size_t num_bases = dim / stride;

    auto slice_shrink = [&](size_t base, size_t j0, size_t j1) {
        const size_t out_base = base >> 1;
        const uint64_t par_hi = bit ^ static_cast<uint64_t>(
            __builtin_parityll(static_cast<uint64_t>(base) & other_mask));
        if (other_lo == 0) {
            k_scale_copy(dptr + 2 * (base + j0 + (static_cast<size_t>(par_hi) << k)),
                         dout + 2 * (out_base + j0), j1 - j0, inv_norm);
            return;
        }
        const int b0 = __builtin_ctzll(other_lo);
        const size_t blk = size_t(1) << b0;
        if (b0 >= 2) {
            for (size_t j = j0; j < j1; j += blk) {
                const uint64_t par = par_hi ^ static_cast<uint64_t>(
                    __builtin_parityll(static_cast<uint64_t>(j) & other_lo));
                const size_t len = std::min(blk, j1 - j);
                k_scale_copy(dptr + 2 * (base + j + (static_cast<size_t>(par) << k)),
                             dout + 2 * (out_base + j), len, inv_norm);
            }
            return;
        }
        const double* p0 = dptr + 2 * base;
        const double* p1 = p0 + 2 * step;
        double* od = dout + 2 * out_base;
        const int lo2 = static_cast<int>(other_lo & 3ULL);
        if (lo2 == 1) slice_fused_shrink_lo2<1>(p0, p1, od, par_hi, j0, j1, other_lo, inv_norm);
        else if (lo2 == 2) slice_fused_shrink_lo2<2>(p0, p1, od, par_hi, j0, j1, other_lo, inv_norm);
        else slice_fused_shrink_lo2<3>(p0, p1, od, par_hi, j0, j1, other_lo, inv_norm);
    };

    if (nt <= 1) {
        for (size_t base = 0; base < dim; base += stride)
            slice_shrink(base, 0, step);
        return;
    }

    if (num_bases >= static_cast<size_t>(nt)) {
        sv_pool().run(nt, [&](int tid, int n) {
            const size_t b0 = (num_bases * tid) / n;
            const size_t b1 = (num_bases * (tid + 1)) / n;
            for (size_t bi = b0; bi < b1; ++bi)
                slice_shrink(bi * stride, 0, step);
        });
    } else {
        const size_t align = (other_lo == 0) ? 1024 : std::max<size_t>(4, size_t(1) << __builtin_ctzll(other_lo));
        const size_t j_unit = std::max(size_t(1), std::min(step, align));
        const size_t n_units = (step + j_unit - 1) / j_unit;
        sv_pool().run(nt, [&](int tid, int n) {
            const size_t u0 = (n_units * tid) / n;
            const size_t u1 = (n_units * (tid + 1)) / n;
            const size_t j0 = u0 * j_unit;
            const size_t j1 = std::min(step, u1 * j_unit);
            if (j0 < j1) {
                for (size_t base = 0; base < dim; base += stride)
                    slice_shrink(base, j0, j1);
            }
        });
    }
}

double sv_parity0_prob(const Statevector::Complex* ptr, size_t dim,
                       uint64_t mask, int sv_threads) {
    const double* dptr = reinterpret_cast<const double*>(ptr);
    if (dim == 0) return 0.0;
    const uint64_t eff_mask = mask & (static_cast<uint64_t>(dim) - 1ULL);
    if (eff_mask == 0) return k_sum_norm_sq(dptr, dim);
    const int nt = clamp_sv_threads(sv_threads, dim);
    const size_t tile_dim = std::min(dim, L2_DIM);
    const size_t n_tiles = dim / tile_dim;
    if (nt <= 1 || n_tiles < static_cast<size_t>(nt)) {
        double acc = 0.0;
        for (size_t t = 0; t < n_tiles; ++t) {
            const size_t base = t * tile_dim;
            acc += slice_parity0_prob(dptr + 2 * base, tile_dim, base, eff_mask);
        }
        return acc;
    }
    std::vector<double> partial(nt, 0.0);
    sv_pool().run(nt, [&](int tid, int n) {
        const size_t t0 = (n_tiles * tid) / n;
        const size_t t1 = (n_tiles * (tid + 1)) / n;
        double acc = 0.0;
        for (size_t t = t0; t < t1; ++t) {
            const size_t base = t * tile_dim;
            acc += slice_parity0_prob(dptr + 2 * base, tile_dim, base, eff_mask);
        }
        partial[tid] = acc;
    });
    double acc = 0.0;
    for (double v : partial) acc += v;
    return acc;
}

void sv_apply_parity_diag_inplace(Statevector::Complex* ptr, size_t dim,
                                  uint64_t mask, Statevector::Complex c0,
                                  Statevector::Complex c1, int sv_threads) {
    if (dim == 0) return;
    double* dptr = reinterpret_cast<double*>(ptr);
    const uint64_t eff_mask = mask & (static_cast<uint64_t>(dim) - 1ULL);
    const int nt = clamp_sv_threads(sv_threads, dim);
    const double c0r = c0.real(), c0i = c0.imag();
    const double c1r = c1.real(), c1i = c1.imag();

    auto do_tile = [&](size_t base, size_t len) {
        double* tp = dptr + 2 * base;
        if (eff_mask == 0) {
            k_cscale_copy(tp, tp, len, c0r, c0i);
            return;
        }
        const uint64_t mask_lo = eff_mask & (len - 1);
        const uint64_t par_hi = static_cast<uint64_t>(
            __builtin_parityll(static_cast<uint64_t>(base) & (eff_mask & ~(len - 1))));
        if (mask_lo == 0) {
            k_cscale_copy(tp, tp, len, par_hi ? c1r : c0r, par_hi ? c1i : c0i);
            return;
        }
        const int b0 = __builtin_ctzll(mask_lo);
        if (b0 >= 2) {
            const size_t blk = size_t(1) << b0;
            for (size_t j = 0; j < len; j += blk) {
                const uint64_t par = par_hi ^ static_cast<uint64_t>(
                    __builtin_parityll(static_cast<uint64_t>(j) & mask_lo));
                const size_t blen = std::min(blk, len - j);
                double* bp = tp + 2 * j;
                k_cscale_copy(bp, bp, blen, par ? c1r : c0r, par ? c1i : c0i);
            }
            return;
        }
        const int lo2 = static_cast<int>(mask_lo & 3ULL);
        if (lo2 == 1) slice_diag_inplace_lo2<1>(tp, base, len, eff_mask, c0r, c0i, c1r, c1i);
        else if (lo2 == 2) slice_diag_inplace_lo2<2>(tp, base, len, eff_mask, c0r, c0i, c1r, c1i);
        else slice_diag_inplace_lo2<3>(tp, base, len, eff_mask, c0r, c0i, c1r, c1i);
    };

    const size_t tile_dim = std::min(dim, L2_DIM);
    const size_t n_tiles = dim / tile_dim;
    if (nt <= 1 || n_tiles < static_cast<size_t>(nt)) {
        for (size_t t = 0; t < n_tiles; ++t) do_tile(t * tile_dim, tile_dim);
        return;
    }
    sv_pool().run(nt, [&](int tid, int n) {
        const size_t t0 = (n_tiles * tid) / n;
        const size_t t1 = (n_tiles * (tid + 1)) / n;
        for (size_t t = t0; t < t1; ++t) do_tile(t * tile_dim, tile_dim);
    });
}

double sv_apply_low_h_hs_and_parity0(Statevector::Complex* ptr, size_t dim,
                                     uint64_t lo_x, uint64_t lo_y,
                                     uint64_t parity_mask, int sv_threads) {
    if (dim == 0) return 0.0;
    double* dptr = reinterpret_cast<double*>(ptr);
    const uint64_t eff_mask = parity_mask & (static_cast<uint64_t>(dim) - 1ULL);
    const int nt = clamp_sv_threads(sv_threads, dim);
    const size_t tile_dim = std::min(dim, TILE_DIM);
    const size_t n_tiles = dim / tile_dim;
    if (nt <= 1 || n_tiles < static_cast<size_t>(nt)) {
        double acc = 0.0;
        for (size_t t = 0; t < n_tiles; ++t) {
            const size_t base = t * tile_dim;
            double* tp = dptr + 2 * base;
            apply_low_tile(tp, tile_dim, lo_x, lo_y);
            acc += slice_parity0_prob(tp, tile_dim, base, eff_mask);
        }
        return acc;
    }
    std::vector<double> partial(nt, 0.0);
    sv_pool().run(nt, [&](int tid, int n) {
        const size_t t0 = (n_tiles * tid) / n;
        const size_t t1 = (n_tiles * (tid + 1)) / n;
        double acc = 0.0;
        for (size_t t = t0; t < t1; ++t) {
            const size_t base = t * tile_dim;
            double* tp = dptr + 2 * base;
            apply_low_tile(tp, tile_dim, lo_x, lo_y);
            acc += slice_parity0_prob(tp, tile_dim, base, eff_mask);
        }
        partial[tid] = acc;
    });
    double acc = 0.0;
    for (double v : partial) acc += v;
    return acc;
}

// ---------- Statevector methods ----------

static size_t checked_statevector_dim(int n) {
    if (n < 0 || n > 30) {
        throw std::runtime_error(
            "statevector dimension out of range (requested " + std::to_string(n) +
            " qubits; dense eager statevector supports 0..30 qubits)");
    }
    return size_t(1) << static_cast<unsigned>(n);
}

Statevector::Statevector(int n) : num_qubits(n), amps(checked_statevector_dim(n), {0.0, 0.0}) {
    amps[0] = {1.0, 0.0};
}

Statevector::Statevector(std::vector<Complex> amplitudes)
    : num_qubits(0), amps(std::move(amplitudes)) {
    int d = static_cast<int>(amps.size());
    assert(d > 0 && (d & (d - 1)) == 0);
    while ((1 << num_qubits) < d) ++num_qubits;
}

void Statevector::h(int q) {
    apply_single_gate_1q(reinterpret_cast<double*>(amps.data()), amps.size(), q, false);
}

void Statevector::hs(int q) {
    apply_single_gate_1q(reinterpret_cast<double*>(amps.data()), amps.size(), q, true);
}

void Statevector::t(int q) {
    const size_t d = amps.size();
    const size_t step = size_t(1) << q;
    const size_t stride = step << 1;
    double* ptr = reinterpret_cast<double*>(amps.data());
    for (size_t base = step; base < d; base += stride)
        k_phase_range(ptr + 2 * base, step, INV_SQRT2, INV_SQRT2);
}

void Statevector::tdg(int q) {
    const size_t d = amps.size();
    const size_t step = size_t(1) << q;
    const size_t stride = step << 1;
    double* ptr = reinterpret_cast<double*>(amps.data());
    for (size_t base = step; base < d; base += stride)
        k_phase_range(ptr + 2 * base, step, INV_SQRT2, -INV_SQRT2);
}

void Statevector::s(int q) {
    const size_t d = amps.size();
    const size_t step = size_t(1) << q;
    const size_t stride = step << 1;
    double* ptr = reinterpret_cast<double*>(amps.data());
    for (size_t base = step; base < d; base += stride)
        k_s_range(ptr + 2 * base, step);
}

void Statevector::x(int q) {
    const size_t d = amps.size();
    const size_t step = size_t(1) << q;
    const size_t stride = step << 1;
    Complex* __restrict__ ptr = amps.data();
    for (size_t base = 0; base < d; base += stride) {
        Complex* p0 = ptr + base;
        Complex* p1 = p0 + step;
        for (size_t j = 0; j < step; ++j)
            std::swap(p0[j], p1[j]);
    }
}

void Statevector::cx(int ctrl, int tgt) {
    const size_t d = amps.size();
    const size_t cbit = size_t(1) << ctrl;
    const size_t tbit = size_t(1) << tgt;
    const size_t lo_bit = (ctrl < tgt) ? cbit : tbit;
    const size_t hi_bit = (ctrl < tgt) ? tbit : cbit;
    const size_t lo_stride = lo_bit << 1;
    const size_t hi_stride = hi_bit << 1;
    Complex* __restrict__ ptr = amps.data();
    if (ctrl > tgt) {
        for (size_t hi = hi_bit; hi < d; hi += hi_stride) {
            const size_t hi_end = hi + hi_bit;
            for (size_t mid = hi; mid < hi_end; mid += lo_stride) {
                Complex* p0 = ptr + mid;
                Complex* p1 = p0 + tbit;
                for (size_t j = 0; j < lo_bit; ++j)
                    std::swap(p0[j], p1[j]);
            }
        }
    } else {
        for (size_t hi = 0; hi < d; hi += hi_stride) {
            const size_t hi_end = hi + hi_bit;
            for (size_t mid = hi + lo_bit; mid < hi_end; mid += lo_stride) {
                Complex* p0 = ptr + mid;
                Complex* p1 = p0 + tbit;
                for (size_t j = 0; j < lo_bit; ++j)
                    std::swap(p0[j], p1[j]);
            }
        }
    }
}

double Statevector::prob0(int q) const {
    double p = 0.0;
    const size_t d = amps.size();
    const size_t step = size_t(1) << q;
    const size_t stride = step << 1;
    const double* ptr = reinterpret_cast<const double*>(amps.data());
    for (size_t base = 0; base < d; base += stride)
        p += k_sum_norm_sq(ptr + 2 * base, step);
    return p;
}

int Statevector::measure(int q, std::mt19937& rng) {
    double p0 = prob0(q);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    int outcome = (dist(rng) < p0) ? 0 : 1;

    const size_t d = amps.size();
    const size_t step = size_t(1) << q;
    const size_t stride = step << 1;
    double norm_sq = (outcome == 0) ? p0 : (1.0 - p0);
    double inv_norm = 1.0 / std::sqrt(norm_sq);
    double* ptr = reinterpret_cast<double*>(amps.data());
    const size_t keep_off = (outcome == 0) ? 0 : step;
    const size_t zero_off = (outcome == 0) ? step : 0;

    for (size_t base = 0; base < d; base += stride) {
        k_scale_range(ptr + 2 * (base + keep_off), step, inv_norm);
        k_zero_range(ptr + 2 * (base + zero_off), step);
    }
    return outcome;
}

void Statevector::reset(int q, std::mt19937& rng) {
    int result = measure(q, rng);
    if (result == 1) x(q);
}

void Statevector::initialize(const std::vector<Complex>& new_amps) {
    assert(static_cast<int>(new_amps.size()) == dim());
    amps = new_amps;
}

// ---------- Extension E2 & E6a: Direct Pauli rotation & fp32 SV kernels ----------

namespace {

template <typename RealT>
void pauli_rot_coeffs(uint64_t x_mask, uint64_t z_mask, double half_theta, int sign,
                      RealT& c_out, std::complex<RealT>& wi_pos_out,
                      std::complex<RealT>& wi_neg_out, int& ny_odd_out) {
    const double c = std::cos(half_theta);
    const double s = std::sin(half_theta);
    const std::complex<double> w(0.0, (sign ? +s : -s));
    const int ny = __builtin_popcountll(x_mask & z_mask) & 3;
    std::complex<double> ipow(1.0, 0.0);
    if (ny == 1) ipow = {0.0, 1.0};
    else if (ny == 2) ipow = {-1.0, 0.0};
    else if (ny == 3) ipow = {0.0, -1.0};
    const std::complex<double> wip = w * ipow;
    c_out = static_cast<RealT>(c);
    wi_pos_out = {static_cast<RealT>(wip.real()), static_cast<RealT>(wip.imag())};
    wi_neg_out = {-wi_pos_out.real(), -wi_pos_out.imag()};
    ny_odd_out = ny & 1;
}

template <typename ComplexT, typename RealT>
void apply_pauli_rot_inplace_impl(ComplexT* ptr, size_t dim,
                                  uint64_t x_mask, uint64_t z_mask,
                                  double half_theta, int sign, int sv_threads) {
    if (dim == 0) return;
    const uint64_t dmask = static_cast<uint64_t>(dim) - 1ULL;
    const uint64_t xm = x_mask & dmask;
    const uint64_t zm = z_mask & dmask;
    if (xm == 0) {
        const double c = std::cos(half_theta);
        const double s = (sign ? +std::sin(half_theta) : -std::sin(half_theta));
        const ComplexT c0(static_cast<RealT>(c), static_cast<RealT>(s));
        const ComplexT c1(static_cast<RealT>(c), static_cast<RealT>(-s));
        if constexpr (std::is_same_v<RealT, double>) {
            sv_apply_parity_diag_inplace(ptr, dim, zm, c0, c1, sv_threads);
        } else {
            sv_f32_apply_parity_diag_inplace(ptr, dim, zm, c0, c1, sv_threads);
        }
        return;
    }

    RealT c;
    ComplexT wi_pos, wi_neg;
    int ny_odd = 0;
    pauli_rot_coeffs<RealT>(xm, zm, half_theta, sign, c, wi_pos, wi_neg, ny_odd);
    const size_t hi_bit = size_t(1) << (63 - __builtin_clzll(xm));
    const size_t stride = hi_bit << 1;
    const size_t n_blocks = dim / stride;
    const int nt = clamp_sv_threads(sv_threads, dim);

    auto do_block = [&](size_t base) {
        for (size_t j = 0; j < hi_bit; ++j) {
            const size_t b = base + j;
            const size_t b2 = b ^ static_cast<size_t>(xm);
            const ComplexT a0 = ptr[b];
            const ComplexT a1 = ptr[b2];
            const ComplexT u_fwd = (__builtin_parityll(static_cast<uint64_t>(b) & zm) == 0)
                                       ? wi_pos : wi_neg;
            const ComplexT u_rev = ny_odd ? -u_fwd : u_fwd;
            ptr[b]  = c * a0 + u_rev * a1;
            ptr[b2] = c * a1 + u_fwd * a0;
        }
    };

    if (nt <= 1) {
        for (size_t base = 0; base < dim; base += stride) do_block(base);
    } else if (n_blocks >= static_cast<size_t>(nt)) {
        sv_pool().run(nt, [&](int tid, int n) {
            const size_t b0 = (n_blocks * tid) / n;
            const size_t b1 = (n_blocks * (tid + 1)) / n;
            for (size_t bi = b0; bi < b1; ++bi) do_block(bi * stride);
        });
    } else {
        sv_pool().run(nt, [&](int tid, int n) {
            const size_t j0 = (hi_bit * tid) / n;
            const size_t j1 = (hi_bit * (tid + 1)) / n;
            for (size_t base = 0; base < dim; base += stride) {
                for (size_t j = j0; j < j1; ++j) {
                    const size_t b = base + j;
                    const size_t b2 = b ^ static_cast<size_t>(xm);
                    const ComplexT a0 = ptr[b];
                    const ComplexT a1 = ptr[b2];
                    const ComplexT u_fwd = (__builtin_parityll(static_cast<uint64_t>(b) & zm) == 0)
                                               ? wi_pos : wi_neg;
                    const ComplexT u_rev = ny_odd ? -u_fwd : u_fwd;
                    ptr[b]  = c * a0 + u_rev * a1;
                    ptr[b2] = c * a1 + u_fwd * a0;
                }
            }
        });
    }
}

template <typename ComplexT, typename RealT>
void promote_pauli_rot_impl(const ComplexT* __restrict__ src, size_t old_dim,
                            uint64_t x_mask, uint64_t z_mask,
                            double half_theta, int sign,
                            ComplexT* __restrict__ dst, int sv_threads) {
    if (old_dim == 0) return;
    const uint64_t dmask = static_cast<uint64_t>(old_dim) - 1ULL;
    const uint64_t xm = x_mask & dmask;
    const uint64_t zm = z_mask & dmask;
    RealT c;
    ComplexT wi_pos, wi_neg;
    int ny_odd = 0;
    pauli_rot_coeffs<RealT>(xm, zm, half_theta, sign, c, wi_pos, wi_neg, ny_odd);
    const int nt = clamp_sv_threads(sv_threads, old_dim << 1);
    ComplexT* __restrict__ dst_hi = dst + old_dim;

    auto do_range = [&](size_t b0, size_t b1) {
        if (xm == 0 && zm == 0) {
            for (size_t b = b0; b < b1; ++b) {
                const ComplexT a = src[b];
                dst[b] = c * a;
                dst_hi[b] = wi_pos * a;
            }
        } else if (xm == 0) {
            for (size_t b = b0; b < b1; ++b) {
                const ComplexT a = src[b];
                dst[b] = c * a;
                dst_hi[b] = (__builtin_parityll(static_cast<uint64_t>(b) & zm) == 0 ? wi_pos : wi_neg) * a;
            }
        } else {
            for (size_t b = b0; b < b1; ++b) {
                const ComplexT a = src[b];
                dst[b] = c * a;
                dst_hi[b ^ static_cast<size_t>(xm)] =
                    (__builtin_parityll(static_cast<uint64_t>(b) & zm) == 0 ? wi_pos : wi_neg) * a;
            }
        }
    };

    if (nt <= 1) {
        do_range(0, old_dim);
    } else {
        sv_pool().run(nt, [&](int tid, int n) {
            const size_t b0 = (old_dim * tid) / n;
            const size_t b1 = (old_dim * (tid + 1)) / n;
            do_range(b0, b1);
        });
    }
}

}  // namespace

void sv_apply_pauli_rot_inplace(Statevector::Complex* ptr, size_t dim,
                                uint64_t x_mask, uint64_t z_mask,
                                double half_theta, int sign, int sv_threads) {
    apply_pauli_rot_inplace_impl<Statevector::Complex, double>(
        ptr, dim, x_mask, z_mask, half_theta, sign, sv_threads);
}

void sv_promote_pauli_rot(const Statevector::Complex* src, size_t old_dim,
                          uint64_t x_mask, uint64_t z_mask,
                          double half_theta, int sign,
                          Statevector::Complex* dst, int sv_threads) {
    promote_pauli_rot_impl<Statevector::Complex, double>(
        src, old_dim, x_mask, z_mask, half_theta, sign, dst, sv_threads);
}

void sv_f32_tensor_magic_block(const ComplexF32* src, size_t old_dim,
                               const ComplexF32* blk_amps, size_t bdim,
                               ComplexF32* dst, int sv_threads) {
    const int nt = clamp_sv_threads(sv_threads, old_dim * bdim);
    auto do_range = [&](size_t i0, size_t i1) {
        for (size_t b = 0; b < bdim; ++b) {
            const ComplexF32 f = blk_amps[b];
            ComplexF32* __restrict__ out = dst + b * old_dim;
            for (size_t i = i0; i < i1; ++i) out[i] = src[i] * f;
        }
    };
    if (nt <= 1) do_range(0, old_dim);
    else sv_pool().run(nt, [&](int tid, int n) {
        do_range((old_dim * tid) / n, (old_dim * (tid + 1)) / n);
    });
}

void sv_f32_apply_h_hs_masks(ComplexF32* ptr, size_t dim,
                             uint64_t x_mask, uint64_t y_mask, int sv_threads) {
    constexpr float INV_S2_F = 0.7071067811865475244f;
    const int nt = clamp_sv_threads(sv_threads, dim);
    uint64_t m = (x_mask | y_mask) & (static_cast<uint64_t>(dim) - 1ULL);
    while (m) {
        const int q = __builtin_ctzll(m);
        m &= m - 1ULL;
        const bool is_y = ((y_mask >> q) & 1ULL) != 0;
        const size_t step = size_t(1) << q;
        const size_t stride = step << 1;
        const size_t n_blocks = dim / stride;
        auto do_block = [&](size_t base) {
            ComplexF32* __restrict__ p0 = ptr + base;
            ComplexF32* __restrict__ p1 = p0 + step;
            if (!is_y) {
                for (size_t j = 0; j < step; ++j) {
                    const ComplexF32 a = p0[j], b = p1[j];
                    p0[j] = (a + b) * INV_S2_F;
                    p1[j] = (a - b) * INV_S2_F;
                }
            } else {
                for (size_t j = 0; j < step; ++j) {
                    const ComplexF32 a = p0[j];
                    const ComplexF32 b(-p1[j].imag(), p1[j].real());
                    p0[j] = (a + b) * INV_S2_F;
                    p1[j] = (a - b) * INV_S2_F;
                }
            }
        };
        if (nt <= 1) {
            for (size_t base = 0; base < dim; base += stride) do_block(base);
        } else if (n_blocks >= static_cast<size_t>(nt)) {
            sv_pool().run(nt, [&](int tid, int n) {
                const size_t b0 = (n_blocks * tid) / n;
                const size_t b1 = (n_blocks * (tid + 1)) / n;
                for (size_t bi = b0; bi < b1; ++bi) do_block(bi * stride);
            });
        } else {
            sv_pool().run(nt, [&](int tid, int n) {
                const size_t j0 = (step * tid) / n;
                const size_t j1 = (step * (tid + 1)) / n;
                for (size_t base = 0; base < dim; base += stride) {
                    ComplexF32* __restrict__ p0 = ptr + base;
                    ComplexF32* __restrict__ p1 = p0 + step;
                    if (!is_y) {
                        for (size_t j = j0; j < j1; ++j) {
                            const ComplexF32 a = p0[j], b = p1[j];
                            p0[j] = (a + b) * INV_S2_F;
                            p1[j] = (a - b) * INV_S2_F;
                        }
                    } else {
                        for (size_t j = j0; j < j1; ++j) {
                            const ComplexF32 a = p0[j];
                            const ComplexF32 b(-p1[j].imag(), p1[j].real());
                            p0[j] = (a + b) * INV_S2_F;
                            p1[j] = (a - b) * INV_S2_F;
                        }
                    }
                }
            });
        }
    }
}

double sv_f32_fused_prob0(const ComplexF32* ptr, size_t dim,
                          int k, uint64_t other_mask, int sv_threads) {
    const uint64_t full_mask = (other_mask | (uint64_t(1) << k)) & (static_cast<uint64_t>(dim) - 1ULL);
    return sv_f32_parity0_prob(ptr, dim, full_mask, sv_threads);
}

void sv_f32_fused_shrink(const ComplexF32* __restrict__ ptr, size_t dim,
                         int k, uint64_t other_mask, uint64_t bit, float inv_norm,
                         ComplexF32* __restrict__ out, int sv_threads) {
    const size_t step = size_t(1) << k;
    const size_t stride = step << 1;
    const size_t n_blocks = dim / stride;
    const uint64_t eff_other = other_mask & (static_cast<uint64_t>(dim) - 1ULL);
    const int nt = clamp_sv_threads(sv_threads, dim);

    auto do_block = [&](size_t bi) {
        const size_t base = bi * stride;
        const size_t out_base = bi * step;
        const ComplexF32* __restrict__ p0 = ptr + base;
        const ComplexF32* __restrict__ p1 = p0 + step;
        ComplexF32* __restrict__ od = out + out_base;
        for (size_t j = 0; j < step; ++j) {
            const uint64_t par = static_cast<uint64_t>(
                __builtin_parityll(static_cast<uint64_t>(base + j) & eff_other));
            const ComplexF32 v = ((par ^ bit) == 0) ? p0[j] : p1[j];
            od[j] = v * inv_norm;
        }
    };

    if (nt <= 1) {
        for (size_t bi = 0; bi < n_blocks; ++bi) do_block(bi);
    } else if (n_blocks >= static_cast<size_t>(nt)) {
        sv_pool().run(nt, [&](int tid, int n) {
            const size_t b0 = (n_blocks * tid) / n;
            const size_t b1 = (n_blocks * (tid + 1)) / n;
            for (size_t bi = b0; bi < b1; ++bi) do_block(bi);
        });
    } else {
        sv_pool().run(nt, [&](int tid, int n) {
            const size_t j0 = (step * tid) / n;
            const size_t j1 = (step * (tid + 1)) / n;
            for (size_t bi = 0; bi < n_blocks; ++bi) {
                const size_t base = bi * stride;
                const size_t out_base = bi * step;
                const ComplexF32* __restrict__ p0 = ptr + base;
                const ComplexF32* __restrict__ p1 = p0 + step;
                ComplexF32* __restrict__ od = out + out_base;
                for (size_t j = j0; j < j1; ++j) {
                    const uint64_t par = static_cast<uint64_t>(
                        __builtin_parityll(static_cast<uint64_t>(base + j) & eff_other));
                    const ComplexF32 v = ((par ^ bit) == 0) ? p0[j] : p1[j];
                    od[j] = v * inv_norm;
                }
            }
        });
    }
}

double sv_f32_parity0_prob(const ComplexF32* ptr, size_t dim,
                           uint64_t mask, int sv_threads) {
    if (dim == 0) return 0.0;
    const uint64_t eff_mask = mask & (static_cast<uint64_t>(dim) - 1ULL);
    const int nt = clamp_sv_threads(sv_threads, dim);
    auto do_range = [&](size_t i0, size_t i1) -> double {
        double acc = 0.0;
        for (size_t i = i0; i < i1; ++i) {
            if (__builtin_parityll(static_cast<uint64_t>(i) & eff_mask) == 0) {
                const double re = ptr[i].real(), im = ptr[i].imag();
                acc += re * re + im * im;
            }
        }
        return acc;
    };
    if (nt <= 1) return do_range(0, dim);
    std::vector<double> partial(nt, 0.0);
    sv_pool().run(nt, [&](int tid, int n) {
        partial[tid] = do_range((dim * tid) / n, (dim * (tid + 1)) / n);
    });
    double acc = 0.0;
    for (double v : partial) acc += v;
    return acc;
}

void sv_f32_apply_parity_diag_inplace(ComplexF32* ptr, size_t dim,
                                      uint64_t mask, ComplexF32 c0,
                                      ComplexF32 c1, int sv_threads) {
    if (dim == 0) return;
    const uint64_t eff_mask = mask & (static_cast<uint64_t>(dim) - 1ULL);
    const int nt = clamp_sv_threads(sv_threads, dim);
    auto do_range = [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            const ComplexF32 f = (__builtin_parityll(static_cast<uint64_t>(i) & eff_mask) == 0) ? c0 : c1;
            ptr[i] *= f;
        }
    };
    if (nt <= 1) do_range(0, dim);
    else sv_pool().run(nt, [&](int tid, int n) {
        do_range((dim * tid) / n, (dim * (tid + 1)) / n);
    });
}

void sv_f32_apply_pauli_rot_inplace(ComplexF32* ptr, size_t dim,
                                    uint64_t x_mask, uint64_t z_mask,
                                    double half_theta, int sign, int sv_threads) {
    apply_pauli_rot_inplace_impl<ComplexF32, float>(
        ptr, dim, x_mask, z_mask, half_theta, sign, sv_threads);
}

void sv_f32_promote_pauli_rot(const ComplexF32* src, size_t old_dim,
                              uint64_t x_mask, uint64_t z_mask,
                              double half_theta, int sign,
                              ComplexF32* dst, int sv_threads) {
    promote_pauli_rot_impl<ComplexF32, float>(
        src, old_dim, x_mask, z_mask, half_theta, sign, dst, sv_threads);
}
