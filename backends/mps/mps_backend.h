#pragma once
// mps_backend.h — Experimental opt-in online compressed-window MPS LiveBackend.
// Kept under backends/mps/ (separate from the core exact `pbc` binary).
//
// Operates strictly on the W_peak-qubit live magic register while all Clifford
// entanglement stays absorbed in the classical PBC frame. Uses exact thin
// Householder QR and one-sided complex Jacobi SVD with bond-dimension cap
// `max_chi` and relative cutoff `svd_eps`.

#include "live_backend.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <vector>

class MpsLiveBackend final : public LiveBackend {
public:
    using Complex = std::complex<double>;

    explicit MpsLiveBackend(int max_chi = 64, double svd_eps = 1e-12)
        : max_chi_(std::max(1, max_chi)), svd_eps_(std::max(0.0, svd_eps)) {}

    int max_live_qubits() const override { return 63; }

    void begin_shot() override {
        sites_.clear();
        ++sessions_;
        step_fid_accum_ = 1.0;
    }

    void prepare(const MagicBlock& b) override {
        const int width = static_cast<int>(sites_.size());
        if (b.first != width || b.size != gadget_size(b.kind))
            throw std::logic_error("mps: invalid magic block");

        constexpr double S2 = 0.7071067811865475;
        constexpr double S8 = 0.3535533905932738;

        if (b.size == 1) {
            Site s{1, 1, std::vector<Complex>(2)};
            s.data[0] = {S2, 0.0};
            if (b.kind == GadgetKind::T)        s.data[1] = {0.5, 0.5};
            else if (b.kind == GadgetKind::Tdg) s.data[1] = {0.5, -0.5};
            else                                s.data[1] = {S2 * std::cos(b.angle), S2 * std::sin(b.angle)};
            sites_.push_back(std::move(s));
        } else if (b.size == 2) {
            const Complex ph = (b.kind == GadgetKind::CS) ? Complex(0.0, 0.5) : Complex(0.0, -0.5);
            std::vector<Complex> M = {{0.5, 0.0}, {0.5, 0.0}, {0.5, 0.0}, ph};
            auto svd = thin_svd(M, 2, 2);
            const int r = std::min(keep_nonzero(svd.S), max_chi_);
            double kept_sq = 0.0, disc_sq = 0.0;
            for (int k = 0; k < svd.r; ++k) {
                const double s2 = svd.S[k] * svd.S[k];
                if (k < r) kept_sq += s2; else disc_sq += s2;
            }
            const double renorm = (kept_sq > 0.0) ? (1.0 / std::sqrt(kept_sq)) : 1.0;
            if (disc_sq > 0.0 && kept_sq + disc_sq > 0.0) {
                step_fid_accum_ *= (kept_sq / (kept_sq + disc_sq));
                total_trunc_error_ += disc_sq;
            }
            Site s0{1, r, std::vector<Complex>(2 * r)};
            Site s1{r, 1, std::vector<Complex>(2 * r)};
            for (int p = 0; p < 2; ++p)
                for (int k = 0; k < r; ++k)
                    s0.at(0, p, k) = svd.U[p * svd.r + k] * (svd.S[k] * renorm);
            for (int k = 0; k < r; ++k)
                for (int p = 0; p < 2; ++p)
                    s1.at(k, p, 0) = svd.Vh[k * 2 + p];
            sites_.push_back(std::move(s0));
            sites_.push_back(std::move(s1));
            peak_bond_dim_ = std::max(peak_bond_dim_, r);
        } else if (b.size == 3) {
            std::vector<Complex> psi(8, {S8, 0.0});
            psi[7] = {-S8, 0.0};
            auto svd0 = thin_svd(psi, 2, 4);
            const int r0 = std::min(keep_nonzero(svd0.S), max_chi_);
            double k0_sq = 0.0, d0_sq = 0.0;
            for (int k = 0; k < svd0.r; ++k) {
                const double s2 = svd0.S[k] * svd0.S[k];
                if (k < r0) k0_sq += s2; else d0_sq += s2;
            }
            const double ren0 = (k0_sq > 0.0) ? (1.0 / std::sqrt(k0_sq)) : 1.0;
            if (d0_sq > 0.0 && k0_sq + d0_sq > 0.0) {
                step_fid_accum_ *= (k0_sq / (k0_sq + d0_sq));
                total_trunc_error_ += d0_sq;
            }
            Site s0{1, r0, std::vector<Complex>(2 * r0)};
            for (int p = 0; p < 2; ++p)
                for (int k = 0; k < r0; ++k)
                    s0.at(0, p, k) = svd0.U[p * svd0.r + k];

            std::vector<Complex> rem(r0 * 4);
            for (int k = 0; k < r0; ++k)
                for (int c = 0; c < 4; ++c)
                    rem[k * 4 + c] = (svd0.S[k] * ren0) * svd0.Vh[k * 4 + c];
            // Reshape (r0, 2, 2) -> (2*r0, 2)
            auto svd1 = thin_svd(rem, 2 * r0, 2);
            const int r1 = std::min(keep_nonzero(svd1.S), max_chi_);
            double k1_sq = 0.0, d1_sq = 0.0;
            for (int k = 0; k < svd1.r; ++k) {
                const double s2 = svd1.S[k] * svd1.S[k];
                if (k < r1) k1_sq += s2; else d1_sq += s2;
            }
            const double ren1 = (k1_sq > 0.0) ? (1.0 / std::sqrt(k1_sq)) : 1.0;
            if (d1_sq > 0.0 && k1_sq + d1_sq > 0.0) {
                step_fid_accum_ *= (k1_sq / (k1_sq + d1_sq));
                total_trunc_error_ += d1_sq;
            }
            Site s1{r0, r1, std::vector<Complex>(r0 * 2 * r1)};
            Site s2{r1, 1, std::vector<Complex>(r1 * 2)};
            for (int k0 = 0; k0 < r0; ++k0)
                for (int p1 = 0; p1 < 2; ++p1)
                    for (int k1 = 0; k1 < r1; ++k1)
                        s1.at(k0, p1, k1) = svd1.U[(k0 * 2 + p1) * svd1.r + k1] * (svd1.S[k1] * ren1);
            for (int k1 = 0; k1 < r1; ++k1)
                for (int p2 = 0; p2 < 2; ++p2)
                    s2.at(k1, p2, 0) = svd1.Vh[k1 * 2 + p2];
            sites_.push_back(std::move(s0));
            sites_.push_back(std::move(s1));
            sites_.push_back(std::move(s2));
            peak_bond_dim_ = std::max(peak_bond_dim_, std::max(r0, r1));
        }

        prep_qubits_ += b.size;
        peak_live_ = std::max(peak_live_, static_cast<int>(sites_.size()));
    }

    int measure_release(const LiveRead& r) override {
        const int W = static_cast<int>(sites_.size());
        if (W != r.width || r.pivot < 0 || r.pivot >= W ||
            (r.h & r.sh) || (W < 64 && ((r.h | r.sh | r.controls) >> W)) ||
            ((r.controls >> r.pivot) & 1ULL))
            throw std::logic_error("mps: invalid read");

        // 1. Apply local H and S-then-H basis changes.
        uint64_t m = r.h | r.sh;
        while (m) {
            const int q = __builtin_ctzll(m);
            m &= m - 1ULL;
            apply_local_1q(sites_[q], ((r.sh >> q) & 1ULL) != 0);
        }

        // 2. Compute exact <Z_S> via left-to-right transfer matrix.
        const uint64_t S_mask = r.controls | (uint64_t(1) << r.pivot);
        const double exp_z = expectation_z(S_mask);
        const double p0 = std::clamp(0.5 * (1.0 + exp_z), 0.0, 1.0);
        const int bit = r.reverse_draw ? (r.uniform < 1.0 - p0) : (r.uniform >= p0);
        const double weight = bit ? (1.0 - p0) : p0;
        if (!(weight > 0.0))
            throw std::runtime_error("mps: empty projection");
        const double inv_norm = 1.0 / std::sqrt(weight);

        // 3. Project onto Z_S = (-1)^bit and release pivot site.
        if (r.controls == 0) {
            Site& ps = sites_[r.pivot];
            const int Dl = ps.Dl, Dr = ps.Dr;
            std::vector<Complex> M(static_cast<size_t>(Dl) * Dr);
            for (int l = 0; l < Dl; ++l)
                for (int rr = 0; rr < Dr; ++rr)
                    M[l * Dr + rr] = ps.at(l, bit, rr) * inv_norm;
            if (W == 1) {
                sites_.clear();
            } else if (r.pivot + 1 < W) {
                absorb_left(M, Dl, Dr, sites_[r.pivot + 1]);
                sites_.erase(sites_.begin() + r.pivot);
            } else {
                absorb_right(sites_[r.pivot - 1], M, Dl, Dr);
                sites_.erase(sites_.begin() + r.pivot);
            }
        } else {
            const int q_min = __builtin_ctzll(S_mask);
            const int q_max = 63 - __builtin_clzll(S_mask);

            // Transform non-pivot sites in [q_min, q_max] by the bond-dim-2 parity MPO.
            std::vector<Complex> piv_mat;
            int piv_rows = 0, piv_cols = 0;
            for (int i = q_min; i <= q_max; ++i) {
                const bool in_s = ((S_mask >> i) & 1ULL) != 0;
                const int ain_dim = (i == q_min) ? 1 : 2;
                const int aout_dim = (i == q_max) ? 1 : 2;
                Site& cur = sites_[i];
                const int Dl = cur.Dl, Dr = cur.Dr;
                if (i == r.pivot) {
                    piv_rows = ain_dim * Dl;
                    piv_cols = aout_dim * Dr;
                    piv_mat.assign(static_cast<size_t>(piv_rows) * piv_cols, {0.0, 0.0});
                    for (int ai = 0; ai < ain_dim; ++ai) {
                        for (int ao = 0; ao < aout_dim; ++ao) {
                            const int aout_val = (i == q_max) ? bit : ao;
                            const int p = ai ^ aout_val;
                            for (int l = 0; l < Dl; ++l)
                                for (int rr = 0; rr < Dr; ++rr)
                                    piv_mat[(ai * Dl + l) * piv_cols + (ao * Dr + rr)] =
                                        cur.at(l, p, rr) * inv_norm;
                        }
                    }
                    continue;
                }
                Site nxt{ain_dim * Dl, aout_dim * Dr,
                         std::vector<Complex>(static_cast<size_t>(ain_dim * Dl) * 2 * (aout_dim * Dr), {0.0, 0.0})};
                for (int ai = 0; ai < ain_dim; ++ai) {
                    for (int p = 0; p < 2; ++p) {
                        const int aout_val = in_s ? (ai ^ p) : ai;
                        int ao = -1;
                        if (i == q_max) {
                            if (aout_val != bit) continue;
                            ao = 0;
                        } else {
                            ao = aout_val;
                        }
                        for (int l = 0; l < Dl; ++l)
                            for (int rr = 0; rr < Dr; ++rr)
                                nxt.at(ai * Dl + l, p, ao * Dr + rr) = cur.at(l, p, rr);
                    }
                }
                cur = std::move(nxt);
            }

            // Absorb pivot matrix into neighbor and remove pivot site.
            if (r.pivot < q_max) {
                absorb_left(piv_mat, piv_rows, piv_cols, sites_[r.pivot + 1]);
            } else {
                absorb_right(sites_[r.pivot - 1], piv_mat, piv_rows, piv_cols);
            }
            sites_.erase(sites_.begin() + r.pivot);

            // Full-chain right-to-left LQ canonicalization + left-to-right truncated SVD
            // ensures orthogonality center sits at every truncated bond so discarded weight
            // is the exact 1-step fidelity loss and the post-truncation state is unit-norm.
            const int n_rem = static_cast<int>(sites_.size());
            if (n_rem >= 2) {
                canonicalize_and_compress(0, n_rem - 1);
            } else if (n_rem == 1) {
                normalize_single_site(sites_[0]);
                peak_bond_dim_ = std::max(peak_bond_dim_, std::max(sites_[0].Dl, sites_[0].Dr));
            }
        }

        if (!sites_.empty()) {
            const double nsq = expectation_z_unnorm(0ULL);
            if (nsq > 0.0 && std::abs(nsq - 1.0) > 1e-12) {
                const double inv_n = 1.0 / std::sqrt(nsq);
                for (auto& c : sites_[0].data) c *= inv_n;
            }
            const double final_nsq = expectation_z_unnorm(0ULL);
            max_norm_err_ = std::max(max_norm_err_, std::abs(final_nsq - 1.0));
        }

        ++reads_;
        return bit;
    }

    void end_shot() noexcept override {
        if (step_fid_accum_ < min_step_fidelity_) min_step_fidelity_ = step_fid_accum_;
        sites_.clear();
    }

    int peak_live() const { return peak_live_; }
    int peak_bond_dim() const { return peak_bond_dim_; }
    double min_step_fidelity() const { return min_step_fidelity_; }
    double total_trunc_error() const { return total_trunc_error_; }
    double max_norm_error() const { return max_norm_err_; }
    double state_norm_sq() const { return sites_.empty() ? 1.0 : expectation_z_unnorm(0ULL); }
    uint64_t reads() const { return reads_; }

    void report(std::ostream& out) const {
        out << std::fixed << std::setprecision(6)
            << "MPS backend: {\"schema\":1,\"backend\":\"online-mps\""
            << ",\"max_chi\":" << max_chi_
            << ",\"svd_eps\":" << std::scientific << std::setprecision(2) << svd_eps_
            << std::fixed << std::setprecision(6)
            << ",\"sessions\":" << sessions_
            << ",\"peak_live\":" << peak_live_
            << ",\"peak_bond_dim\":" << peak_bond_dim_
            << ",\"prepared_qubits\":" << prep_qubits_
            << ",\"read_release\":" << reads_
            << ",\"min_step_fidelity\":" << min_step_fidelity_
            << ",\"total_trunc_error\":" << std::scientific << std::setprecision(3) << total_trunc_error_
            << "}\n";
    }

    void write_json(std::ostream& out) const {
        out << std::fixed << std::setprecision(6)
            << "{\"backend\":\"online-mps\""
            << ",\"max_chi\":" << max_chi_
            << ",\"svd_eps\":" << std::scientific << std::setprecision(2) << svd_eps_
            << std::fixed << std::setprecision(6)
            << ",\"sessions\":" << sessions_
            << ",\"peak_live\":" << peak_live_
            << ",\"peak_bond_dim\":" << peak_bond_dim_
            << ",\"prepared_qubits\":" << prep_qubits_
            << ",\"read_release\":" << reads_
            << ",\"min_step_fidelity\":" << min_step_fidelity_
            << ",\"total_trunc_error\":" << std::scientific << std::setprecision(3) << total_trunc_error_
            << "}";
    }

private:
    struct Site {
        int Dl = 1;
        int Dr = 1;
        std::vector<Complex> data;
        Complex& at(int l, int p, int r) { return data[(static_cast<size_t>(l) * 2 + p) * Dr + r]; }
        const Complex& at(int l, int p, int r) const { return data[(static_cast<size_t>(l) * 2 + p) * Dr + r]; }
    };

    struct QrRes {
        int m = 0, n = 0, k = 0;
        std::vector<Complex> Q;  // m x k
        std::vector<Complex> R;  // k x n
    };

    struct SvdRes {
        int m = 0, n = 0, r = 0;
        std::vector<Complex> U;   // m x r
        std::vector<double>  S;   // r (descending)
        std::vector<Complex> Vh;  // r x n
    };

    int max_chi_;
    double svd_eps_;
    std::vector<Site> sites_;
    uint64_t sessions_ = 0;
    uint64_t prep_qubits_ = 0;
    uint64_t reads_ = 0;
    int peak_live_ = 0;
    int peak_bond_dim_ = 1;
    double step_fid_accum_ = 1.0;
    double min_step_fidelity_ = 1.0;
    double total_trunc_error_ = 0.0;
    double max_norm_err_ = 0.0;

    static void normalize_single_site(Site& s) {
        double nsq = 0.0;
        for (const auto& c : s.data) nsq += std::norm(c);
        if (nsq > 0.0) {
            const double inv = 1.0 / std::sqrt(nsq);
            for (auto& c : s.data) c *= inv;
        }
    }

    static void apply_local_1q(Site& s, bool is_hs) {
        constexpr double INV_S2 = 0.7071067811865475;
        for (int l = 0; l < s.Dl; ++l) {
            for (int r = 0; r < s.Dr; ++r) {
                const Complex a = s.at(l, 0, r);
                Complex b = s.at(l, 1, r);
                if (is_hs) b = Complex(-b.imag(), b.real());
                s.at(l, 0, r) = (a + b) * INV_S2;
                s.at(l, 1, r) = (a - b) * INV_S2;
            }
        }
    }

    double expectation_z_unnorm(uint64_t S_mask) const {
        std::vector<Complex> E(1, {1.0, 0.0});
        int E_dim = 1;
        for (size_t i = 0; i < sites_.size(); ++i) {
            const Site& A = sites_[i];
            const double sgn = ((S_mask >> i) & 1ULL) ? -1.0 : 1.0;
            const int Dl = A.Dl, Dr = A.Dr;
            if (Dl != E_dim) throw std::logic_error("mps: bond mismatch");
            std::vector<Complex> E_new(static_cast<size_t>(Dr) * Dr, {0.0, 0.0});
            std::vector<Complex> T(static_cast<size_t>(Dl) * Dr, {0.0, 0.0});
            for (int p = 0; p < 2; ++p) {
                const double w = (p == 0) ? 1.0 : sgn;
                // T(lp, r) = sum_l E(lp, l) * A(l, p, r)
                for (int lp = 0; lp < Dl; ++lp) {
                    for (int r = 0; r < Dr; ++r) {
                        Complex acc{0.0, 0.0};
                        for (int l = 0; l < Dl; ++l)
                            acc += E[lp * Dl + l] * A.at(l, p, r);
                        T[lp * Dr + r] = acc;
                    }
                }
                // E_new(rp, r) += w * sum_lp conj(A(lp, p, rp)) * T(lp, r)
                for (int rp = 0; rp < Dr; ++rp) {
                    for (int r = 0; r < Dr; ++r) {
                        Complex acc{0.0, 0.0};
                        for (int lp = 0; lp < Dl; ++lp)
                            acc += std::conj(A.at(lp, p, rp)) * T[lp * Dr + r];
                        E_new[rp * Dr + r] += w * acc;
                    }
                }
            }
            E.swap(E_new);
            E_dim = Dr;
        }
        return E[0].real();
    }

    double expectation_z(uint64_t S_mask) const {
        const double norm_sq = expectation_z_unnorm(0ULL);
        if (!(norm_sq > 1e-30)) return 0.0;
        const double num = expectation_z_unnorm(S_mask);
        return std::clamp(num / norm_sq, -1.0, 1.0);
    }

    static void absorb_left(const std::vector<Complex>& M, int rows, int cols, Site& target) {
        if (cols != target.Dl) throw std::logic_error("mps: absorb_left mismatch");
        Site out{rows, target.Dr, std::vector<Complex>(static_cast<size_t>(rows) * 2 * target.Dr, {0.0, 0.0})};
        for (int i = 0; i < rows; ++i)
            for (int p = 0; p < 2; ++p)
                for (int r = 0; r < target.Dr; ++r) {
                    Complex acc{0.0, 0.0};
                    for (int k = 0; k < cols; ++k)
                        acc += M[i * cols + k] * target.at(k, p, r);
                    out.at(i, p, r) = acc;
                }
        target = std::move(out);
    }

    static void absorb_right(Site& target, const std::vector<Complex>& M, int rows, int cols) {
        if (target.Dr != rows) throw std::logic_error("mps: absorb_right mismatch");
        Site out{target.Dl, cols, std::vector<Complex>(static_cast<size_t>(target.Dl) * 2 * cols, {0.0, 0.0})};
        for (int l = 0; l < target.Dl; ++l)
            for (int p = 0; p < 2; ++p)
                for (int j = 0; j < cols; ++j) {
                    Complex acc{0.0, 0.0};
                    for (int k = 0; k < rows; ++k)
                        acc += target.at(l, p, k) * M[k * cols + j];
                    out.at(l, p, j) = acc;
                }
        target = std::move(out);
    }

    static QrRes thin_qr(const std::vector<Complex>& A, int m, int n) {
        // Unconditionally stable complex Householder QR: A = Q * R, Q^H Q = I_k.
        // Handles collinear and rank-deficient columns (e.g., parity-MPO boundary sites).
        const int k = std::min(m, n);
        std::vector<Complex> R_full = A;  // m x n
        std::vector<std::vector<Complex>> vs(k);
        std::vector<double> betas(k, 0.0);

        for (int j = 0; j < k; ++j) {
            const int len = m - j;
            std::vector<Complex> x(len);
            double norm_sq = 0.0;
            for (int i = 0; i < len; ++i) {
                x[i] = R_full[(j + i) * n + j];
                norm_sq += std::norm(x[i]);
            }
            const double norm_x = std::sqrt(norm_sq);
            if (norm_x < 1e-15) continue;

            const double abs_x0 = std::abs(x[0]);
            const Complex phase = (abs_x0 > 0.0) ? (x[0] / abs_x0) : Complex(1.0, 0.0);
            x[0] += phase * norm_x;

            double vnorm_sq = 0.0;
            for (int i = 0; i < len; ++i) vnorm_sq += std::norm(x[i]);
            if (vnorm_sq < 1e-30) continue;
            const double beta = 2.0 / vnorm_sq;
            betas[j] = beta;
            vs[j] = std::move(x);
            const auto& v = vs[j];

            for (int col = j; col < n; ++col) {
                Complex dot{0.0, 0.0};
                for (int i = 0; i < len; ++i)
                    dot += std::conj(v[i]) * R_full[(j + i) * n + col];
                const Complex scale = beta * dot;
                for (int i = 0; i < len; ++i)
                    R_full[(j + i) * n + col] -= v[i] * scale;
            }
        }

        QrRes res;
        res.m = m; res.n = n; res.k = k;
        res.Q.assign(static_cast<size_t>(m) * k, {0.0, 0.0});
        for (int c = 0; c < k; ++c) res.Q[c * k + c] = {1.0, 0.0};
        for (int j = k - 1; j >= 0; --j) {
            if (betas[j] == 0.0) continue;
            const int len = m - j;
            const auto& v = vs[j];
            const double beta = betas[j];
            for (int col = j; col < k; ++col) {
                Complex dot{0.0, 0.0};
                for (int i = 0; i < len; ++i)
                    dot += std::conj(v[i]) * res.Q[(j + i) * k + col];
                const Complex scale = beta * dot;
                for (int i = 0; i < len; ++i)
                    res.Q[(j + i) * k + col] -= v[i] * scale;
            }
        }

        res.R.assign(static_cast<size_t>(k) * n, {0.0, 0.0});
        for (int i = 0; i < k; ++i)
            for (int col = i; col < n; ++col)
                res.R[i * n + col] = R_full[i * n + col];
        return res;
    }

    static SvdRes jacobi_svd_tall(const std::vector<Complex>& A, int m, int n) {
        // Requires m >= n. Returns A = U * diag(S) * Vh.
        std::vector<Complex> U = A;
        std::vector<Complex> V(static_cast<size_t>(n) * n, {0.0, 0.0});
        for (int i = 0; i < n; ++i) V[i * n + i] = {1.0, 0.0};

        constexpr double TOL = 1e-14;
        constexpr int MAX_SWEEPS = 60;
        for (int sweep = 0; sweep < MAX_SWEEPS; ++sweep) {
            bool converged = true;
            for (int i = 0; i < n; ++i) {
                for (int j = i + 1; j < n; ++j) {
                    double a = 0.0, b = 0.0;
                    Complex c{0.0, 0.0};
                    for (int row = 0; row < m; ++row) {
                        const Complex ui = U[row * n + i];
                        const Complex uj = U[row * n + j];
                        a += std::norm(ui);
                        b += std::norm(uj);
                        c += std::conj(ui) * uj;
                    }
                    const double abs_c = std::abs(c);
                    const double scale = std::sqrt(a * b);
                    if (abs_c <= TOL * std::max(scale, 1e-30)) continue;
                    converged = false;
                    const Complex eiphi = c / abs_c;
                    const Complex eimphi = std::conj(eiphi);
                    const double tau = (b - a) / (2.0 * abs_c);
                    const double t = ((tau >= 0.0) ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                    const double cs = 1.0 / std::sqrt(1.0 + t * t);
                    const double sn = t * cs;
                    const Complex sn_p = sn * eiphi;
                    const Complex sn_m = sn * eimphi;
                    for (int row = 0; row < m; ++row) {
                        const Complex ui = U[row * n + i];
                        const Complex uj = U[row * n + j];
                        U[row * n + i] = cs * ui - sn_m * uj;
                        U[row * n + j] = sn_p * ui + cs * uj;
                    }
                    for (int row = 0; row < n; ++row) {
                        const Complex vi = V[row * n + i];
                        const Complex vj = V[row * n + j];
                        V[row * n + i] = cs * vi - sn_m * vj;
                        V[row * n + j] = sn_p * vi + cs * vj;
                    }
                }
            }
            if (converged) break;
        }

        std::vector<double> norms(n, 0.0);
        std::vector<int> order(n);
        for (int j = 0; j < n; ++j) {
            double ns = 0.0;
            for (int row = 0; row < m; ++row) ns += std::norm(U[row * n + j]);
            norms[j] = std::sqrt(ns);
            order[j] = j;
        }
        std::sort(order.begin(), order.end(), [&](int x, int y) { return norms[x] > norms[y]; });

        SvdRes res;
        res.m = m; res.n = n; res.r = n;
        res.U.assign(static_cast<size_t>(m) * n, {0.0, 0.0});
        res.S.resize(n);
        res.Vh.assign(static_cast<size_t>(n) * n, {0.0, 0.0});
        for (int k = 0; k < n; ++k) {
            const int src = order[k];
            const double sig = norms[src];
            res.S[k] = sig;
            if (sig > 1e-15) {
                const double inv = 1.0 / sig;
                for (int row = 0; row < m; ++row) res.U[row * n + k] = U[row * n + src] * inv;
            }
            for (int col = 0; col < n; ++col)
                res.Vh[k * n + col] = std::conj(V[col * n + src]);
        }
        return res;
    }

    static SvdRes thin_svd(const std::vector<Complex>& A, int m, int n) {
        if (m >= n) {
            auto qr = thin_qr(A, m, n);
            auto svd = jacobi_svd_tall(qr.R, qr.k, n);
            SvdRes out;
            out.m = m; out.n = n; out.r = svd.r;
            out.S = std::move(svd.S);
            out.Vh = std::move(svd.Vh);
            out.U.assign(static_cast<size_t>(m) * out.r, {0.0, 0.0});
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < out.r; ++j) {
                    Complex acc{0.0, 0.0};
                    for (int t = 0; t < qr.k; ++t)
                        acc += qr.Q[i * qr.k + t] * svd.U[t * svd.r + j];
                    out.U[i * out.r + j] = acc;
                }
            return out;
        }
        // Wide matrix: SVD(A^H) = U1 S V1^H => A = V1 S U1^H
        std::vector<Complex> Ah(static_cast<size_t>(n) * m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                Ah[j * m + i] = std::conj(A[i * n + j]);
        auto s1 = thin_svd(Ah, n, m);
        SvdRes out;
        out.m = m; out.n = n; out.r = s1.r;
        out.S = std::move(s1.S);
        out.U.assign(static_cast<size_t>(m) * out.r, {0.0, 0.0});
        out.Vh.assign(static_cast<size_t>(out.r) * n, {0.0, 0.0});
        for (int i = 0; i < m; ++i)
            for (int k = 0; k < out.r; ++k)
                out.U[i * out.r + k] = std::conj(s1.Vh[k * m + i]);
        for (int k = 0; k < out.r; ++k)
            for (int j = 0; j < n; ++j)
                out.Vh[k * n + j] = std::conj(s1.U[j * s1.r + k]);
        return out;
    }

    static int keep_nonzero(const std::vector<double>& S) {
        if (S.empty()) return 1;
        const double thresh = 1e-13 * std::max(S[0], 1e-30);
        int r = 1;
        for (size_t i = 1; i < S.size(); ++i) {
            if (S[i] > thresh) ++r;
        }
        return r;
    }

    void canonicalize_and_compress(int lo, int hi) {
        // Right-to-left LQ (via QR of transpose) across [hi, lo+1].
        for (int i = hi; i > lo; --i) {
            Site& A = sites_[i];
            const int rows = A.Dl, cols = 2 * A.Dr;
            // Transpose A into (cols x rows), thin QR -> Q(cols, k), R(k, rows)
            std::vector<Complex> At(static_cast<size_t>(cols) * rows);
            for (int l = 0; l < rows; ++l)
                for (int c = 0; c < cols; ++c)
                    At[c * rows + l] = std::conj(A.data[l * cols + c]);
            auto qr = thin_qr(At, cols, rows);
            const int k = qr.k;
            // L = R^H (rows x k), Q_right = Q^H (k x cols)
            std::vector<Complex> L(static_cast<size_t>(rows) * k);
            for (int l = 0; l < rows; ++l)
                for (int t = 0; t < k; ++t)
                    L[l * k + t] = std::conj(qr.R[t * rows + l]);
            Site right{k, A.Dr, std::vector<Complex>(static_cast<size_t>(k) * cols)};
            for (int t = 0; t < k; ++t)
                for (int c = 0; c < cols; ++c)
                    right.data[t * cols + c] = std::conj(qr.Q[c * k + t]);
            A = std::move(right);
            absorb_right(sites_[i - 1], L, rows, k);
        }

        // Left-to-right truncated SVD across [lo, hi-1].
        for (int i = lo; i < hi; ++i) {
            Site& A = sites_[i];
            const int rows = A.Dl * 2, cols = A.Dr;
            auto svd = thin_svd(A.data, rows, cols);
            const double s0 = svd.S.empty() ? 0.0 : svd.S[0];
            const double cutoff = svd_eps_ * s0;
            int k = 0;
            for (int j = 0; j < svd.r && j < max_chi_; ++j) {
                if (j == 0 || svd.S[j] > cutoff) ++k;
                else break;
            }
            if (k < 1) k = 1;
            double kept_sq = 0.0, disc_sq = 0.0;
            for (int j = 0; j < svd.r; ++j) {
                const double s2 = svd.S[j] * svd.S[j];
                if (j < k) kept_sq += s2;
                else       disc_sq += s2;
            }
            double renorm = 1.0;
            const double tot_sq = kept_sq + disc_sq;
            if (disc_sq > 0.0 && tot_sq > 0.0) {
                step_fid_accum_ *= (kept_sq / tot_sq);
                total_trunc_error_ += disc_sq;
            }
            if (kept_sq > 0.0) renorm = 1.0 / std::sqrt(kept_sq);

            Site left{A.Dl, k, std::vector<Complex>(static_cast<size_t>(rows) * k)};
            for (int r_i = 0; r_i < rows; ++r_i)
                for (int j = 0; j < k; ++j)
                    left.data[r_i * k + j] = svd.U[r_i * svd.r + j];
            A = std::move(left);

            std::vector<Complex> SV(static_cast<size_t>(k) * cols);
            for (int j = 0; j < k; ++j) {
                const double sc = svd.S[j] * renorm;
                for (int c = 0; c < cols; ++c)
                    SV[j * cols + c] = sc * svd.Vh[j * cols + c];
            }
            absorb_left(SV, k, cols, sites_[i + 1]);
            peak_bond_dim_ = std::max(peak_bond_dim_, k);
        }
    }
};
