// routed_backend.h — Fixed logical-to-physical slot mapping, calibration-aware
// birth placement, hardware-assisted pivot selection, and KMB 2-approximation
// Steiner-tree parity routing (with exact 4-pass parity fan-in) on arbitrary coupling graphs.
#pragma once

#include "hw_profile.h"
#include "live_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <limits>
#include <ostream>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct RoutedCx {
    int ctrl;
    int target;
};

// Exact 4-pass unitary CNOT sequence realizing x_root ^= xor_{t in terminals \ {root}} x_t
// using only physical edges of `prof`, preserving every non-root qubit (terminals, live
// non-terminal bystanders, and idle |0> ancillas).
//
// `terminals` must contain `root` (and all live terminal vertices).
// `is_live[v]` is true iff physical qubit v currently holds a live magic state.
inline std::vector<RoutedCx> steiner_parity_cxs(const hw::DeviceProfile& prof,
                                                const std::vector<int>& terminals,
                                                int root,
                                                const std::vector<bool>& is_live) {
    // Deduplicate terminals and ensure root is present.
    std::vector<int> terms;
    terms.reserve(terminals.size() + 1);
    std::vector<bool> is_term(static_cast<size_t>(prof.n_qubits), false);
    if (root < 0 || root >= prof.n_qubits)
        throw std::runtime_error("steiner_parity_cxs: root out of range");
    terms.push_back(root);
    is_term[static_cast<size_t>(root)] = true;
    for (int t : terminals) {
        if (t < 0 || t >= prof.n_qubits)
            throw std::runtime_error("steiner_parity_cxs: terminal out of range");
        if (!is_term[static_cast<size_t>(t)]) {
            is_term[static_cast<size_t>(t)] = true;
            terms.push_back(t);
        }
    }
    if (terms.size() <= 1) return {};

    // Fast exact star check: if every non-root terminal is directly adjacent to root.
    bool all_adj = true;
    for (size_t i = 1; i < terms.size(); ++i) {
        if (!prof.find_edge(terms[i], root)) { all_adj = false; break; }
    }
    if (all_adj) {
        std::vector<RoutedCx> out;
        out.reserve(terms.size() - 1);
        for (size_t i = 1; i < terms.size(); ++i) out.push_back({terms[i], root});
        return out;
    }

    // 1. KMB 2-approximation Steiner tree: Prim MST on metric closure over `terms`.
    const size_t nt = terms.size();
    std::vector<bool> in_mst(nt, false);
    std::vector<double> key(nt, std::numeric_limits<double>::infinity());
    std::vector<int> mst_par(nt, -1);
    key[0] = 0.0;
    for (size_t step = 0; step < nt; ++step) {
        int u = -1;
        double best = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < nt; ++i) {
            if (!in_mst[i] && key[i] < best) {
                best = key[i];
                u = static_cast<int>(i);
            }
        }
        if (u < 0) throw std::runtime_error("steiner_parity_cxs: disconnected terminal set");
        in_mst[static_cast<size_t>(u)] = true;
        for (size_t v = 0; v < nt; ++v) {
            if (in_mst[v]) continue;
            const double d = prof.edge_cost(terms[static_cast<size_t>(u)], terms[v]);
            if (d < key[v]) {
                key[v] = d;
                mst_par[v] = u;
            }
        }
    }

    // 2. Union shortest paths into induced subgraph.
    std::vector<std::vector<int>> sub_adj(static_cast<size_t>(prof.n_qubits));
    auto add_sub_edge = [&](int a, int b) {
        if (std::find(sub_adj[static_cast<size_t>(a)].begin(),
                      sub_adj[static_cast<size_t>(a)].end(), b) ==
            sub_adj[static_cast<size_t>(a)].end()) {
            sub_adj[static_cast<size_t>(a)].push_back(b);
            sub_adj[static_cast<size_t>(b)].push_back(a);
        }
    };
    for (size_t i = 1; i < nt; ++i) {
        const auto path = prof.reconstruct_path(terms[static_cast<size_t>(mst_par[i])], terms[i]);
        if (path.size() < 2)
            throw std::runtime_error("steiner_parity_cxs: no path between terminals");
        for (size_t k = 0; k + 1 < path.size(); ++k) {
            add_sub_edge(path[k], path[k + 1]);
        }
    }

    // 3. Rooted BFS spanning tree on induced subgraph (drops any cycles).
    std::vector<int> parent(static_cast<size_t>(prof.n_qubits), -1);
    std::vector<bool> vis(static_cast<size_t>(prof.n_qubits), false);
    std::vector<std::vector<int>> children(static_cast<size_t>(prof.n_qubits));
    std::queue<int> q;
    vis[static_cast<size_t>(root)] = true;
    q.push(root);
    while (!q.empty()) {
        const int u = q.front();
        q.pop();
        for (int v : sub_adj[static_cast<size_t>(u)]) {
            if (vis[static_cast<size_t>(v)]) continue;
            vis[static_cast<size_t>(v)] = true;
            parent[static_cast<size_t>(v)] = u;
            children[static_cast<size_t>(u)].push_back(v);
            q.push(v);
        }
    }

    // 4. Prune non-terminal degree-1 leaves iteratively.
    std::vector<bool> kept(static_cast<size_t>(prof.n_qubits), false);
    for (int v = 0; v < prof.n_qubits; ++v) kept[static_cast<size_t>(v)] = vis[static_cast<size_t>(v)];
    std::vector<int> rem_ch(static_cast<size_t>(prof.n_qubits), 0);
    std::queue<int> leaves;
    for (int v = 0; v < prof.n_qubits; ++v) {
        if (!kept[static_cast<size_t>(v)]) continue;
        rem_ch[static_cast<size_t>(v)] = static_cast<int>(children[static_cast<size_t>(v)].size());
        if (v != root && !is_term[static_cast<size_t>(v)] && rem_ch[static_cast<size_t>(v)] == 0) {
            leaves.push(v);
        }
    }
    while (!leaves.empty()) {
        const int v = leaves.front();
        leaves.pop();
        kept[static_cast<size_t>(v)] = false;
        const int p = parent[static_cast<size_t>(v)];
        if (p >= 0) {
            --rem_ch[static_cast<size_t>(p)];
            if (p != root && !is_term[static_cast<size_t>(p)] && rem_ch[static_cast<size_t>(p)] == 0) {
                leaves.push(p);
            }
        }
    }

    // 5. Build pre_order and post_order over kept non-root vertices.
    std::vector<int> pre_order;
    std::vector<int> stk;
    for (int c : children[static_cast<size_t>(root)]) {
        if (kept[static_cast<size_t>(c)]) stk.push_back(c);
    }
    while (!stk.empty()) {
        const int u = stk.back();
        stk.pop_back();
        pre_order.push_back(u);
        for (int c : children[static_cast<size_t>(u)]) {
            if (kept[static_cast<size_t>(c)]) stk.push_back(c);
        }
    }
    std::vector<int> post_order(pre_order.rbegin(), pre_order.rend());

    // m[v] = 1 for terminals and idle |0> ancillas, 0 for live non-terminal bystanders.
    std::vector<uint8_t> m(static_cast<size_t>(prof.n_qubits), 1);
    for (int v : pre_order) {
        const bool live = (v < static_cast<int>(is_live.size())) && is_live[static_cast<size_t>(v)];
        m[static_cast<size_t>(v)] = (is_term[static_cast<size_t>(v)] || !live) ? 1 : 0;
    }

    // 6. Emit exact 4-pass unitary CNOT sequence on edges (v -> parent[v]).
    std::vector<RoutedCx> cxs;
    cxs.reserve(pre_order.size() * 4);
    for (int v : pre_order) {
        if (m[static_cast<size_t>(v)] == 0) cxs.push_back({v, parent[static_cast<size_t>(v)]});
    }
    for (int v : post_order) {
        cxs.push_back({v, parent[static_cast<size_t>(v)]});
    }
    for (int v : pre_order) {
        if (parent[static_cast<size_t>(v)] != root) cxs.push_back({v, parent[static_cast<size_t>(v)]});
    }
    for (int v : post_order) {
        if (parent[static_cast<size_t>(v)] != root && m[static_cast<size_t>(v)] == 0) {
            cxs.push_back({v, parent[static_cast<size_t>(v)]});
        }
    }
    return cxs;
}

class RoutedLiveBackend final : public LiveBackend {
    using Clock = std::chrono::steady_clock;

    LiveBackend& inner_;
    hw::DeviceProfile profile_;
    double mean_t2_us_ = 150.0;
    std::vector<double> centrality_; // mean err_dist from p to all others

    struct AgeTerm {
        double base_val = 0.0;
        double ctrl_coeff = 0.0;
    };
    struct ShotErrTerm {
        double err_base = 0.0;
        double idle_ctrl_coeff = 0.0;
    };
    static constexpr size_t MAX_STORED_SHOTS = 250000;

    static void update_frontier(std::vector<AgeTerm>& frontier, double base_val, double ctrl_coeff) {
        for (const auto& p : frontier) {
            if (p.base_val >= base_val && p.ctrl_coeff >= ctrl_coeff) return;
        }
        frontier.erase(
            std::remove_if(frontier.begin(), frontier.end(),
                           [&](const AgeTerm& p) {
                               return p.base_val <= base_val && p.ctrl_coeff <= ctrl_coeff;
                           }),
            frontier.end());
        frontier.push_back({base_val, ctrl_coeff});
    }

    static double eval_frontier(const std::vector<AgeTerm>& frontier, double ctrl_us) {
        double best = 0.0;
        for (const auto& p : frontier) {
            best = std::max(best, p.base_val + p.ctrl_coeff * ctrl_us);
        }
        return best;
    }

    // Per-shot fixed logical-to-physical mapping
    bool in_shot_ = false;
    std::string effective_pivot_policy_ = "unspecified";
    std::vector<int> slot_to_phys_;
    std::vector<int> phys_to_slot_;
    std::vector<double> phys_birth_us_;
    std::vector<int> phys_birth_ctrl_steps_;
    double shot_clock_us_ = 0.0;
    int shot_ctrl_steps_ = 0;
    double shot_err_1q_ = 0.0;
    double shot_err_2q_ = 0.0;
    double shot_err_ro_ = 0.0;
    double shot_err_idle_ = 0.0;
    double shot_idle_ctrl_coeff_ = 0.0;

    // Aggregated metrics
    uint64_t shots_ = 0;
    uint64_t reads_ = 0;
    uint64_t all_to_all_cx_ = 0;
    uint64_t routed_cx_ = 0;
    uint64_t routed_2q_depth_ = 0;
    uint64_t live_bystander_passes_ = 0;
    double sum_shot_time_us_ = 0.0;
    uint64_t sum_shot_ctrl_steps_ = 0;
    double max_age_us_ = 0.0;
    double sum_age_us_ = 0.0;
    uint64_t sum_age_ctrl_steps_ = 0;
    uint64_t retired_qubits_ = 0;
    double max_age_over_t2_ = 0.0;
    std::vector<AgeTerm> max_age_us_frontier_;
    std::vector<AgeTerm> max_age_t2_frontier_;
    double est_err_1q_ = 0.0;
    double est_err_2q_ = 0.0;
    double est_err_ro_ = 0.0;
    double est_err_idle_ = 0.0;
    double sum_idle_ctrl_coeff_ = 0.0;
    double sum_shot_fidelity_ = 0.0;
    std::vector<ShotErrTerm> shot_err_terms_;
    double routing_ctrl_ns_ = 0.0;
    uint64_t routing_calls_ = 0;
    std::vector<uint64_t> phys_use_count_;

    int pick_idle_qubit(const std::vector<int>& anchor_set, bool prefer_close) const {
        const int n = profile_.n_qubits;
        int best_p = -1;
        double best_score = std::numeric_limits<double>::infinity();
        for (int p = 0; p < n; ++p) {
            if (phys_to_slot_[static_cast<size_t>(p)] >= 0) continue;
            double dist_term = 0.0;
            if (!anchor_set.empty()) {
                double sum = 0.0;
                double mn = std::numeric_limits<double>::infinity();
                for (int a : anchor_set) {
                    const double d = profile_.edge_cost(p, a);
                    sum += d;
                    if (d < mn) mn = d;
                }
                dist_term = prefer_close ? mn : (sum / static_cast<double>(anchor_set.size()));
            } else {
                dist_term = centrality_[static_cast<size_t>(p)];
            }
            const auto& qs = profile_.qubits[static_cast<size_t>(p)];
            const double t2_ratio = qs.t2_us / std::max(1.0, mean_t2_us_);
            const double score = dist_term + 2.0 * qs.err_ro - 0.05 * t2_ratio;
            if (score < best_score) {
                best_score = score;
                best_p = p;
            }
        }
        if (best_p < 0)
            throw std::runtime_error("RoutedLiveBackend: no idle physical qubit available");
        return best_p;
    }

public:
    RoutedLiveBackend(LiveBackend& inner, hw::DeviceProfile profile)
        : inner_(inner), profile_(std::move(profile)) {
        if (!profile_.finalized) profile_.finalize();
        mean_t2_us_ = profile_.mean_t2_us();
        const int n = profile_.n_qubits;
        centrality_.assign(static_cast<size_t>(n), 0.0);
        if (profile_.is_complete) {
            const double c = (n > 1) ? profile_.edge_cost(0, 1) : 0.0;
            centrality_.assign(static_cast<size_t>(n), c);
        } else {
            for (int u = 0; u < n; ++u) {
                double s = 0.0;
                for (int v = 0; v < n; ++v) if (v != u) s += profile_.edge_cost(u, v);
                centrality_[static_cast<size_t>(u)] = (n > 1) ? (s / static_cast<double>(n - 1)) : 0.0;
            }
        }
        phys_to_slot_.assign(static_cast<size_t>(n), -1);
        phys_birth_us_.assign(static_cast<size_t>(n), -1.0);
        phys_birth_ctrl_steps_.assign(static_cast<size_t>(n), -1);
        phys_use_count_.assign(static_cast<size_t>(n), 0);
    }

    const hw::DeviceProfile& profile() const { return profile_; }
    void set_pivot_policy(std::string policy) { effective_pivot_policy_ = std::move(policy); }
    const std::string& pivot_policy() const { return effective_pivot_policy_; }

    int max_live_qubits() const override {
        return std::min(inner_.max_live_qubits(), std::min(63, profile_.n_qubits));
    }

    void begin_shot() override {
        inner_.begin_shot();
        in_shot_ = true;
        ++shots_;
        slot_to_phys_.clear();
        phys_to_slot_.assign(static_cast<size_t>(profile_.n_qubits), -1);
        phys_birth_us_.assign(static_cast<size_t>(profile_.n_qubits), -1.0);
        phys_birth_ctrl_steps_.assign(static_cast<size_t>(profile_.n_qubits), -1);
        shot_clock_us_ = 0.0;
        shot_ctrl_steps_ = 0;
        shot_err_1q_ = shot_err_2q_ = shot_err_ro_ = shot_err_idle_ = 0.0;
        shot_idle_ctrl_coeff_ = 0.0;
    }

    void begin_batch_round() override { inner_.begin_batch_round(); }
    void end_batch_round() override { inner_.end_batch_round(); }

    void prepare(const MagicBlock& block) override {
        inner_.prepare(block);
        shot_clock_us_ += profile_.t_prep_us;
        std::vector<int> block_phys;
        block_phys.reserve(static_cast<size_t>(block.size));
        for (int u = 0; u < block.size; ++u) {
            const int p = (u == 0) ? pick_idle_qubit(slot_to_phys_, false)
                                   : pick_idle_qubit(block_phys, true);
            const int slot = static_cast<int>(slot_to_phys_.size());
            slot_to_phys_.push_back(p);
            phys_to_slot_[static_cast<size_t>(p)] = slot;
            phys_birth_us_[static_cast<size_t>(p)] = shot_clock_us_;
            phys_birth_ctrl_steps_[static_cast<size_t>(p)] = shot_ctrl_steps_;
            ++phys_use_count_[static_cast<size_t>(p)];
            block_phys.push_back(p);
        }
    }

    int choose_pivot(uint64_t live_sup, const int* slot_ages, int width) override {
        const int n_live = static_cast<int>(slot_to_phys_.size());
        if (width != n_live || live_sup == 0) return -1;
        int best_k = -1;
        double best_score = std::numeric_limits<double>::infinity();
        uint64_t m = live_sup;
        while (m) {
            const int k = __builtin_ctzll(m);
            m &= m - 1ULL;
            if (k >= n_live) continue;
            const int pk = slot_to_phys_[static_cast<size_t>(k)];
            double dsum = 0.0;
            uint64_t m2 = live_sup;
            while (m2) {
                const int j = __builtin_ctzll(m2);
                m2 &= m2 - 1ULL;
                if (j == k || j >= n_live) continue;
                dsum += profile_.edge_cost(slot_to_phys_[static_cast<size_t>(j)], pk);
            }
            const auto& qk = profile_.qubits[static_cast<size_t>(pk)];
            const double age = slot_ages ? static_cast<double>(slot_ages[k]) : 1.0;
            const double t2_inv = mean_t2_us_ / std::max(1.0, qk.t2_us);
            const double score = dsum + 5.0 * qk.err_ro - 0.15 * age * t2_inv;
            if (score < best_score) {
                best_score = score;
                best_k = k;
            }
        }
        return best_k;
    }

    int measure_release(const LiveRead& read) override {
        const int bit = inner_.measure_release(read);
        const int n_live = static_cast<int>(slot_to_phys_.size());
        if (read.pivot < 0 || read.pivot >= n_live)
            throw std::runtime_error("RoutedLiveBackend: pivot out of range");

        const auto t0 = Clock::now();
        const int root = slot_to_phys_[static_cast<size_t>(read.pivot)];
        std::vector<int> terms;
        terms.push_back(root);
        uint64_t ctrl_m = read.controls;
        while (ctrl_m) {
            const int s = __builtin_ctzll(ctrl_m);
            ctrl_m &= ctrl_m - 1ULL;
            if (s < n_live) terms.push_back(slot_to_phys_[static_cast<size_t>(s)]);
        }
        std::vector<bool> is_live(static_cast<size_t>(profile_.n_qubits), false);
        for (int p : slot_to_phys_) is_live[static_cast<size_t>(p)] = true;
        std::vector<bool> is_term(static_cast<size_t>(profile_.n_qubits), false);
        for (int p : terms) is_term[static_cast<size_t>(p)] = true;

        const auto routed = steiner_parity_cxs(profile_, terms, root, is_live);

        // ASAP parallel 2q depth & duration across disjoint physical qubits.
        std::vector<int> q_layer(static_cast<size_t>(profile_.n_qubits), 0);
        std::vector<double> q_time(static_cast<size_t>(profile_.n_qubits), 0.0);
        int max_layer = 0;
        double max_2q_us = 0.0;
        double read_err_2q = 0.0;
        uint64_t bystander_touches = 0;
        for (const auto& cx : routed) {
            const int u = cx.ctrl, v = cx.target;
            const auto* e = profile_.find_edge(u, v);
            const double te = e ? e->t_2q_us : profile_.default_t_2q_us;
            const double ee = e ? e->err_2q : profile_.default_err_2q;
            const int nl = std::max(q_layer[static_cast<size_t>(u)],
                                    q_layer[static_cast<size_t>(v)]) + 1;
            const double nt = std::max(q_time[static_cast<size_t>(u)],
                                       q_time[static_cast<size_t>(v)]) + te;
            q_layer[static_cast<size_t>(u)] = q_layer[static_cast<size_t>(v)] = nl;
            q_time[static_cast<size_t>(u)] = q_time[static_cast<size_t>(v)] = nt;
            if (nl > max_layer) max_layer = nl;
            if (nt > max_2q_us) max_2q_us = nt;
            read_err_2q += ee;
            if (is_live[static_cast<size_t>(u)] && !is_term[static_cast<size_t>(u)]) ++bystander_touches;
            if (is_live[static_cast<size_t>(v)] && !is_term[static_cast<size_t>(v)]) ++bystander_touches;
        }
        const auto t1 = Clock::now();
        routing_ctrl_ns_ += static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        ++routing_calls_;

        // Single-qubit basis rotation error & time
        uint64_t h_m = read.h | read.sh;
        double read_err_1q = 0.0;
        if (h_m) {
            shot_clock_us_ += profile_.t_1q_us;
            while (h_m) {
                const int s = __builtin_ctzll(h_m);
                h_m &= h_m - 1ULL;
                if (s < n_live) {
                    const int p = slot_to_phys_[static_cast<size_t>(s)];
                    read_err_1q += profile_.qubits[static_cast<size_t>(p)].err_1q;
                }
            }
        }
        shot_clock_us_ += max_2q_us;
        const auto& qr = profile_.qubits[static_cast<size_t>(root)];
        shot_clock_us_ += qr.t_ro_us;
        // Every adaptive PBC read is consumed by the classical controller.
        shot_clock_us_ += profile_.t_link_us;
        ++shot_ctrl_steps_;

        const double birth = phys_birth_us_[static_cast<size_t>(root)];
        const int birth_steps = phys_birth_ctrl_steps_[static_cast<size_t>(root)];
        const double age_us = (birth >= 0.0) ? (shot_clock_us_ - birth) : 0.0;
        const int age_ctrl_steps = (birth >= 0.0 && birth_steps >= 0) ? (shot_ctrl_steps_ - birth_steps) : 0;
        const double t2_ratio = (qr.t2_us > 0.0) ? (age_us / qr.t2_us) : 0.0;
        const double t2_ctrl_coeff = (qr.t2_us > 0.0) ? (static_cast<double>(age_ctrl_steps) / qr.t2_us) : 0.0;
        if (age_us > max_age_us_) max_age_us_ = age_us;
        if (t2_ratio > max_age_over_t2_) max_age_over_t2_ = t2_ratio;
        update_frontier(max_age_us_frontier_, age_us, static_cast<double>(age_ctrl_steps));
        update_frontier(max_age_t2_frontier_, t2_ratio, t2_ctrl_coeff);
        sum_age_us_ += age_us;
        sum_age_ctrl_steps_ += static_cast<uint64_t>(age_ctrl_steps);
        ++retired_qubits_;

        shot_err_1q_ += read_err_1q;
        shot_err_2q_ += read_err_2q;
        shot_err_ro_ += qr.err_ro;
        shot_err_idle_ += t2_ratio;
        shot_idle_ctrl_coeff_ += t2_ctrl_coeff;

        all_to_all_cx_ += static_cast<uint64_t>(__builtin_popcountll(read.controls));
        routed_cx_ += static_cast<uint64_t>(routed.size());
        routed_2q_depth_ += static_cast<uint64_t>(max_layer);
        live_bystander_passes_ += bystander_touches;
        ++reads_;

        // Release pivot with zero physical SWAPs: update classical slot->phys map.
        phys_to_slot_[static_cast<size_t>(root)] = -1;
        phys_birth_us_[static_cast<size_t>(root)] = -1.0;
        phys_birth_ctrl_steps_[static_cast<size_t>(root)] = -1;
        slot_to_phys_.erase(slot_to_phys_.begin() + read.pivot);
        for (int s = read.pivot; s < static_cast<int>(slot_to_phys_.size()); ++s) {
            phys_to_slot_[static_cast<size_t>(slot_to_phys_[static_cast<size_t>(s)])] = s;
        }
        return bit;
    }

    void end_shot() noexcept override {
        if (in_shot_) {
            for (int p : slot_to_phys_) {
                const double birth = phys_birth_us_[static_cast<size_t>(p)];
                const int birth_steps = phys_birth_ctrl_steps_[static_cast<size_t>(p)];
                if (birth >= 0.0) {
                    const double age_us = shot_clock_us_ - birth;
                    const int age_ctrl_steps = (birth_steps >= 0) ? (shot_ctrl_steps_ - birth_steps) : 0;
                    const auto& q = profile_.qubits[static_cast<size_t>(p)];
                    const double t2_ratio = (q.t2_us > 0.0) ? (age_us / q.t2_us) : 0.0;
                    const double t2_ctrl_coeff = (q.t2_us > 0.0) ? (static_cast<double>(age_ctrl_steps) / q.t2_us) : 0.0;
                    if (age_us > max_age_us_) max_age_us_ = age_us;
                    if (t2_ratio > max_age_over_t2_) max_age_over_t2_ = t2_ratio;
                    update_frontier(max_age_us_frontier_, age_us, static_cast<double>(age_ctrl_steps));
                    update_frontier(max_age_t2_frontier_, t2_ratio, t2_ctrl_coeff);
                    sum_age_us_ += age_us;
                    sum_age_ctrl_steps_ += static_cast<uint64_t>(age_ctrl_steps);
                    ++retired_qubits_;
                    shot_err_idle_ += t2_ratio;
                    shot_idle_ctrl_coeff_ += t2_ctrl_coeff;
                }
                phys_to_slot_[static_cast<size_t>(p)] = -1;
                phys_birth_us_[static_cast<size_t>(p)] = -1.0;
                phys_birth_ctrl_steps_[static_cast<size_t>(p)] = -1;
            }
            sum_shot_time_us_ += shot_clock_us_;
            sum_shot_ctrl_steps_ += static_cast<uint64_t>(shot_ctrl_steps_);
            est_err_1q_ += shot_err_1q_;
            est_err_2q_ += shot_err_2q_;
            est_err_ro_ += shot_err_ro_;
            est_err_idle_ += shot_err_idle_;
            sum_idle_ctrl_coeff_ += shot_idle_ctrl_coeff_;
            const double err_base = shot_err_1q_ + shot_err_2q_ + shot_err_ro_ + shot_err_idle_;
            sum_shot_fidelity_ += std::exp(-err_base);
            if (shot_err_terms_.size() < MAX_STORED_SHOTS) {
                shot_err_terms_.push_back({err_base, shot_idle_ctrl_coeff_});
            }
            slot_to_phys_.clear();
            in_shot_ = false;
        }
        inner_.end_shot();
    }

    uint64_t all_to_all_cx() const { return all_to_all_cx_; }
    uint64_t routed_cx() const { return routed_cx_; }
    uint64_t routed_2q_depth() const { return routed_2q_depth_; }
    uint64_t live_bystander_passes() const { return live_bystander_passes_; }
    double cx_overhead() const {
        return all_to_all_cx_ ? (static_cast<double>(routed_cx_) / static_cast<double>(all_to_all_cx_))
                              : 1.0;
    }
    double shot_ms(double ctrl_step_us = 0.0) const {
        const double c = std::max(0.0, ctrl_step_us);
        return shots_
            ? (((sum_shot_time_us_ + c * static_cast<double>(sum_shot_ctrl_steps_)) / static_cast<double>(shots_)) / 1e3)
            : 0.0;
    }
    double mean_age_us(double ctrl_step_us = 0.0) const {
        const double c = std::max(0.0, ctrl_step_us);
        return retired_qubits_
            ? ((sum_age_us_ + c * static_cast<double>(sum_age_ctrl_steps_)) / static_cast<double>(retired_qubits_))
            : 0.0;
    }
    double max_age_us(double ctrl_step_us = 0.0) const {
        const double c = std::max(0.0, ctrl_step_us);
        if (c == 0.0) return max_age_us_;
        return std::max(max_age_us_, eval_frontier(max_age_us_frontier_, c));
    }
    double max_age_over_t2(double ctrl_step_us = 0.0) const {
        const double c = std::max(0.0, ctrl_step_us);
        if (c == 0.0) return max_age_over_t2_;
        return std::max(max_age_over_t2_, eval_frontier(max_age_t2_frontier_, c));
    }
    double est_err_idle_per_shot(double ctrl_step_us = 0.0) const {
        const double c = std::max(0.0, ctrl_step_us);
        const double denom = static_cast<double>(std::max<uint64_t>(1, shots_));
        return (est_err_idle_ + c * sum_idle_ctrl_coeff_) / denom;
    }
    static std::string esc_json_str(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        static const char hex[] = "0123456789abcdef";
                        out += "\\u00";
                        out.push_back(hex[(c >> 4) & 0xF]);
                        out.push_back(hex[c & 0xF]);
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        return out;
    }

    double heuristic_survival_proxy(double ctrl_step_us = 0.0) const {
        if (!shots_) return 1.0;
        const double c = std::max(0.0, ctrl_step_us);
        if (c == 0.0) return sum_shot_fidelity_ / static_cast<double>(shots_);
        if (shot_err_terms_.size() == shots_) {
            double acc = 0.0;
            for (const auto& t : shot_err_terms_) {
                acc += std::exp(-(t.err_base + c * t.idle_ctrl_coeff));
            }
            return acc / static_cast<double>(shots_);
        }
        const double denom = static_cast<double>(shots_);
        const double mean_err = (est_err_1q_ + est_err_2q_ + est_err_ro_ + est_err_idle_ + c * sum_idle_ctrl_coeff_) / denom;
        return std::exp(-mean_err);
    }
    double routing_ctrl_us_mean() const {
        return routing_calls_ ? ((routing_ctrl_ns_ / static_cast<double>(routing_calls_)) / 1e3) : 0.0;
    }
    const std::vector<uint64_t>& phys_use_count() const { return phys_use_count_; }

    void print_summary(std::ostream& out, double host_ctrl_us = 0.0, bool include_routing_ctrl = false) const {
        const double h_us = std::max(0.0, host_ctrl_us);
        const double r_us = include_routing_ctrl ? routing_ctrl_us_mean() : 0.0;
        const double applied_ctrl_us = h_us + r_us;
        out << "\n=== Routed Hardware Report (" << profile_.name << ", " << profile_.topology
            << ", pivot=" << effective_pivot_policy_ << ") ===\n"
            << std::fixed
            << "All-to-all CX: " << all_to_all_cx_
            << "  Routed CX: " << routed_cx_
            << "  Overhead: " << std::setprecision(3) << cx_overhead() << "x"
            << "  Routed 2q depth: " << routed_2q_depth_
            << "  Bystander passes: " << live_bystander_passes_ << "\n"
            << "Shot: " << std::setprecision(3) << shot_ms(applied_ctrl_us) << " ms"
            << "  MeanAge: " << std::setprecision(1) << mean_age_us(applied_ctrl_us) << " us"
            << "  MaxAge: " << max_age_us(applied_ctrl_us) << " us"
            << "  MaxAge/T2: " << std::setprecision(4) << max_age_over_t2(applied_ctrl_us)
            << "  HeuristicSurvivalProxy: " << std::setprecision(5) << heuristic_survival_proxy(applied_ctrl_us) << "\n"
            << "Online routing compute: " << std::setprecision(3) << routing_ctrl_us_mean()
            << " us/step  (t_link = " << profile_.t_link_us
            << " us, host_ctrl = " << h_us
            << " us, applied_ctrl = " << applied_ctrl_us << " us/step)\n";
    }

    void write_json(std::ostream& out, double host_ctrl_us = 0.0, bool include_routing_ctrl = false) const {
        const double denom = static_cast<double>(std::max<uint64_t>(1, shots_));
        const double h_us = std::max(0.0, host_ctrl_us);
        const double r_us = include_routing_ctrl ? routing_ctrl_us_mean() : 0.0;
        const double applied_ctrl_us = h_us + r_us;
        out << std::fixed
            << "{\"profile\":\"" << esc_json_str(profile_.name) << "\""
            << ",\"topology\":\"" << esc_json_str(profile_.topology) << "\""
            << ",\"effective_pivot_policy\":\"" << esc_json_str(effective_pivot_policy_) << "\""
            << ",\"n_qubits\":" << profile_.n_qubits
            << ",\"mean_degree\":" << std::setprecision(3) << profile_.mean_degree()
            << ",\"t_link_us\":" << std::setprecision(3) << profile_.t_link_us
            << ",\"host_ctrl_us\":" << std::setprecision(3) << h_us
            << ",\"applied_ctrl_us\":" << std::setprecision(3) << applied_ctrl_us
            << ",\"includes_host_ctrl_latency\":" << (h_us > 0.0 ? "true" : "false")
            << ",\"includes_routing_ctrl_latency\":" << (include_routing_ctrl ? "true" : "false")
            << ",\"timing_components\":[\"t_prep_us\",\"t_1q_us\",\"routed_2q_asap_us\",\"t_ro_us\",\"t_link_us\""
            << (h_us > 0.0 ? ",\"host_ctrl_p50_us\"" : "")
            << (include_routing_ctrl ? ",\"routing_ctrl_us_mean\"" : "")
            << "]"
            << ",\"native_cs_ccz\":" << (profile_.native_cs_ccz ? "true" : "false")
            << ",\"all_to_all_cx\":" << all_to_all_cx_
            << ",\"routed_cx\":" << routed_cx_
            << ",\"cx_overhead\":" << std::setprecision(4) << cx_overhead()
            << ",\"routed_2q_depth\":" << routed_2q_depth_
            << ",\"live_bystander_passes\":" << live_bystander_passes_
            << ",\"shot_ms\":" << std::setprecision(4) << shot_ms(applied_ctrl_us)
            << ",\"hw_only_shot_ms\":" << std::setprecision(4) << shot_ms(0.0)
            << ",\"mean_age_us\":" << std::setprecision(3) << mean_age_us(applied_ctrl_us)
            << ",\"max_age_us\":" << std::setprecision(3) << max_age_us(applied_ctrl_us)
            << ",\"max_age_over_t2\":" << std::setprecision(6) << max_age_over_t2(applied_ctrl_us)
            << ",\"hw_only_max_age_over_t2\":" << std::setprecision(6) << max_age_over_t2(0.0)
            << ",\"est_err_1q\":" << std::setprecision(6) << (est_err_1q_ / denom)
            << ",\"est_err_2q\":" << std::setprecision(6) << (est_err_2q_ / denom)
            << ",\"est_err_ro\":" << std::setprecision(6) << (est_err_ro_ / denom)
            << ",\"est_err_idle\":" << std::setprecision(6) << est_err_idle_per_shot(applied_ctrl_us)
            << ",\"heuristic_survival_proxy\":" << std::setprecision(6) << heuristic_survival_proxy(applied_ctrl_us)
            << ",\"routing_ctrl_us_mean\":" << std::setprecision(3) << routing_ctrl_us_mean()
            << ",\"phys_use_count\":[";
        for (size_t i = 0; i < phys_use_count_.size(); ++i) {
            if (i) out << ",";
            out << phys_use_count_[i];
        }
        out << "]}";
    }
};
