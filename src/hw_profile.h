// hw_profile.h — Declarative hardware profile, topology generators, zero-dep
// JSON loader, and built-in architecture presets for PBC-MinMem (Session 3).
//
// Everything lives in namespace hw to avoid clashing with HardwareProfile in
// src/hw_report.h.
#pragma once

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace hw {

struct QubitSpec {
    double t1_us = 250.0;
    double t2_us = 150.0;
    double err_ro = 1e-2;
    double t_ro_us = 1.0;
    double err_1q = 3e-4;
};

struct EdgeSpec {
    int u = 0;
    int v = 0;
    double err_2q = 5e-3;
    double t_2q_us = 0.10;
};

struct DeviceProfile {
    std::string name = "generic-all-to-all";
    std::string topology = "all-to-all";
    std::string arch_preset;
    int n_qubits = 64;

    double t_prep_us = 0.1;
    double t_1q_us = 0.03;
    double t_link_us = 0.2;
    double default_t1_us = 250.0;
    double default_t2_us = 150.0;
    double default_err_ro = 1e-2;
    double default_t_ro_us = 1.0;
    double default_err_1q = 3e-4;
    double default_err_2q = 5e-3;
    double default_t_2q_us = 0.10;
    double shuttle_us = 0.0;
    bool native_cs_ccz = false;

    std::vector<QubitSpec> qubits;
    std::vector<EdgeSpec> edges;

    // Finalized caches
    bool finalized = false;
    bool is_complete = false;
    EdgeSpec default_complete_edge_{};
    std::vector<std::vector<std::pair<int, int>>> adj; // u -> {(v, edge_idx)}
    std::vector<int> hop_dist;                         // n*n flattened
    std::vector<double> err_dist;                      // n*n flattened
    std::vector<int> next_hop;                         // n*n flattened

    static double edge_weight(const EdgeSpec& e) {
        const double err = std::max(0.0, e.err_2q);
        const double t2q = std::max(0.0, e.t_2q_us);
        return std::max(1e-9, err) + 1e-6 * t2q + 1e-7;
    }

    QubitSpec default_qubit() const {
        return {default_t1_us, default_t2_us, default_err_ro, default_t_ro_us, default_err_1q};
    }

    void finalize() {
        finalized = false;
        if (n_qubits < 1 || n_qubits > 4096)
            throw std::runtime_error("hw::DeviceProfile: n_qubits must be in [1, 4096]");
        if (!arch_preset.empty()) {
            std::string ap = arch_preset;
            for (char& ch : ap) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (ap != "ion-qccd" && ap != "neutral-atom" && ap != "sc-heavyhex" && ap != "ftqc-lattice") {
                throw std::runtime_error(
                    "hw::DeviceProfile: unknown arch_preset '" + arch_preset +
                    "' (expected ion-qccd, neutral-atom, sc-heavyhex, or ftqc-lattice)");
            }
            arch_preset = ap;
        }
        auto check_nonneg = [](const char* label, double v) {
            if (!std::isfinite(v) || v < 0.0)
                throw std::runtime_error(std::string("hw::DeviceProfile: ") + label + " must be finite and >= 0");
        };
        auto check_pos = [](const char* label, double v) {
            if (!std::isfinite(v) || v <= 0.0)
                throw std::runtime_error(std::string("hw::DeviceProfile: ") + label + " must be finite and > 0");
        };
        auto check_prob = [](const char* label, double v) {
            if (!std::isfinite(v) || v < 0.0 || v > 1.0)
                throw std::runtime_error(std::string("hw::DeviceProfile: ") + label + " must be in [0, 1]");
        };
        check_nonneg("t_prep_us", t_prep_us);
        check_nonneg("t_1q_us", t_1q_us);
        check_nonneg("t_link_us", t_link_us);
        check_nonneg("t1_us", default_t1_us);
        check_pos("t2_us", default_t2_us);
        check_nonneg("t_ro_us", default_t_ro_us);
        check_nonneg("t_2q_us", default_t_2q_us);
        check_nonneg("shuttle_us", shuttle_us);
        check_prob("err_1q", default_err_1q);
        check_prob("err_2q", default_err_2q);
        check_prob("err_ro", default_err_ro);

        // Ensure qubits vector is sized and populated with defaults where unset.
        if (static_cast<int>(qubits.size()) < n_qubits) {
            const size_t old = qubits.size();
            qubits.resize(static_cast<size_t>(n_qubits), default_qubit());
            for (size_t i = old; i < qubits.size(); ++i) qubits[i] = default_qubit();
        } else if (static_cast<int>(qubits.size()) > n_qubits) {
            throw std::runtime_error("hw::DeviceProfile: qubit override index exceeds n_qubits");
        }
        for (const auto& q : qubits) {
            check_nonneg("qubit.t1_us", q.t1_us);
            check_pos("qubit.t2_us", q.t2_us);
            check_nonneg("qubit.t_ro_us", q.t_ro_us);
            check_prob("qubit.err_1q", q.err_1q);
            check_prob("qubit.err_ro", q.err_ro);
        }

        // O(1) fast path for uniform all-to-all/complete topology without per-edge overrides.
        if (is_complete && edges.empty()) {
            default_complete_edge_ = {0, (n_qubits > 1) ? 1 : 0, default_err_2q, default_t_2q_us};
            adj.clear();
            hop_dist.clear();
            err_dist.clear();
            next_hop.clear();
            finalized = true;
            return;
        }
        if (is_complete && !edges.empty()) {
            if (n_qubits > 512) {
                throw std::runtime_error(
                    "hw::DeviceProfile: per-edge overrides on all-to-all topology require n_qubits <= 512");
            }
            std::vector<EdgeSpec> overrides = std::move(edges);
            edges.clear();
            edges.reserve(static_cast<size_t>(n_qubits) * static_cast<size_t>(n_qubits - 1) / 2);
            for (int u = 0; u < n_qubits; ++u) {
                for (int v = u + 1; v < n_qubits; ++v) {
                    edges.push_back({u, v, default_err_2q, default_t_2q_us});
                }
            }
            for (const auto& ov : overrides) edges.push_back(ov);
            is_complete = false;
        }

        // Deduplicate undirected edges (last write wins so JSON overrides apply cleanly).
        std::map<std::pair<int, int>, EdgeSpec> dedup;
        for (const auto& raw : edges) {
            if (raw.u < 0 || raw.u >= n_qubits || raw.v < 0 || raw.v >= n_qubits)
                throw std::runtime_error("hw::DeviceProfile: edge endpoint out of range");
            check_prob("edge.err_2q", raw.err_2q);
            check_nonneg("edge.t_2q_us", raw.t_2q_us);
            if (raw.u == raw.v) continue;
            EdgeSpec e = raw;
            if (e.u > e.v) std::swap(e.u, e.v);
            dedup[{e.u, e.v}] = e;
        }
        edges.clear();
        edges.reserve(dedup.size());
        for (auto& kv : dedup) edges.push_back(kv.second);

        adj.assign(static_cast<size_t>(n_qubits), {});
        for (int i = 0; i < static_cast<int>(edges.size()); ++i) {
            const auto& e = edges[static_cast<size_t>(i)];
            adj[static_cast<size_t>(e.u)].push_back({e.v, i});
            adj[static_cast<size_t>(e.v)].push_back({e.u, i});
        }

        const size_t n = static_cast<size_t>(n_qubits);
        const int INF_H = 1000000000;
        const double INF_D = std::numeric_limits<double>::infinity();
        hop_dist.assign(n * n, INF_H);
        err_dist.assign(n * n, INF_D);
        next_hop.assign(n * n, -1);

        // Unweighted BFS for hop_dist
        std::queue<int> q;
        for (int s = 0; s < n_qubits; ++s) {
            int* hd = &hop_dist[static_cast<size_t>(s) * n];
            hd[s] = 0;
            q.push(s);
            while (!q.empty()) {
                const int u = q.front();
                q.pop();
                for (const auto& [v, _] : adj[static_cast<size_t>(u)]) {
                    if (hd[v] == INF_H) {
                        hd[v] = hd[u] + 1;
                        q.push(v);
                    }
                }
            }
        }

        // Dijkstra for err_dist and next_hop (from s toward t)
        for (int s = 0; s < n_qubits; ++s) {
            double* ed = &err_dist[static_cast<size_t>(s) * n];
            int* nh = &next_hop[static_cast<size_t>(s) * n];
            ed[s] = 0.0;
            nh[s] = s;
            using P = std::pair<double, int>;
            std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
            pq.push({0.0, s});
            while (!pq.empty()) {
                const auto [du, u] = pq.top();
                pq.pop();
                if (du > ed[u] + 1e-18) continue;
                for (const auto& [v, ei] : adj[static_cast<size_t>(u)]) {
                    const double nd = du + edge_weight(edges[static_cast<size_t>(ei)]);
                    if (nd < ed[v] - 1e-18) {
                        ed[v] = nd;
                        nh[v] = (u == s) ? v : nh[u];
                        pq.push({nd, v});
                    }
                }
            }
        }
        if (n_qubits > 1 && !is_connected())
            throw std::runtime_error("hw::DeviceProfile: device coupling graph is disconnected");
        finalized = true;
    }

    int hop(int u, int v) const {
        if (is_complete) return (u == v) ? 0 : 1;
        return hop_dist[static_cast<size_t>(u) * n_qubits + static_cast<size_t>(v)];
    }

    double edge_cost(int u, int v) const {
        if (is_complete) return (u == v) ? 0.0 : edge_weight(default_complete_edge_);
        return err_dist[static_cast<size_t>(u) * n_qubits + static_cast<size_t>(v)];
    }

    const EdgeSpec* find_edge(int u, int v) const {
        if (is_complete) return (u != v && u >= 0 && u < n_qubits && v >= 0 && v < n_qubits)
                                    ? &default_complete_edge_ : nullptr;
        for (const auto& [nb, ei] : adj[static_cast<size_t>(u)]) {
            if (nb == v) return &edges[static_cast<size_t>(ei)];
        }
        return nullptr;
    }

    bool is_connected() const {
        if (n_qubits <= 1 || is_complete) return true;
        for (int v = 0; v < n_qubits; ++v) {
            if (hop(0, v) >= 1000000000) return false;
        }
        return true;
    }

    double mean_degree() const {
        if (n_qubits == 0) return 0.0;
        if (is_complete) return static_cast<double>(std::max(0, n_qubits - 1));
        return (2.0 * static_cast<double>(edges.size())) / static_cast<double>(n_qubits);
    }

    int max_degree() const {
        if (is_complete) return std::max(0, n_qubits - 1);
        int mx = 0;
        for (const auto& lst : adj) mx = std::max(mx, static_cast<int>(lst.size()));
        return mx;
    }

    double mean_t2_us() const {
        if (qubits.empty()) return default_t2_us;
        double sum = 0.0;
        for (const auto& q : qubits) sum += q.t2_us;
        return sum / static_cast<double>(qubits.size());
    }

    std::vector<int> reconstruct_path(int u, int v) const {
        std::vector<int> path;
        if (u < 0 || u >= n_qubits || v < 0 || v >= n_qubits) return path;
        if (u == v) return {u};
        if (is_complete) return {u, v};
        if (next_hop[static_cast<size_t>(u) * n_qubits + static_cast<size_t>(v)] < 0) return path;
        int cur = u;
        path.push_back(cur);
        for (int guard = 0; cur != v && guard <= n_qubits; ++guard) {
            cur = next_hop[static_cast<size_t>(cur) * n_qubits + static_cast<size_t>(v)];
            if (cur < 0) { path.clear(); return path; }
            path.push_back(cur);
        }
        return (cur == v) ? path : std::vector<int>{};
    }
};

namespace detail_hw {

inline std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

inline int parse_pos_int(const std::string& s, const std::string& ctx) {
    int v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || v < 1)
        throw std::runtime_error("invalid positive integer in " + ctx + ": '" + s + "'");
    return v;
}

inline std::pair<int, int> parse_pair(const std::string& s, char sep) {
    const auto pos = s.find(sep);
    if (pos == std::string::npos)
        throw std::runtime_error("invalid topology dimension specification: " + s);
    const int a = parse_pos_int(s.substr(0, pos), "topology '" + s + "'");
    const int b = parse_pos_int(s.substr(pos + 1), "topology '" + s + "'");
    return {a, b};
}

}  // namespace detail_hw

inline void generate_topology(DeviceProfile& prof, const std::string& spec_raw) {
    const std::string spec = detail_hw::to_lower(spec_raw);
    prof.topology = spec;
    prof.edges.clear();
    prof.is_complete = false;
    prof.finalized = false;

    if (spec == "all-to-all" || spec == "complete") {
        if (prof.n_qubits < 1 || prof.n_qubits > 4096)
            throw std::runtime_error("all-to-all n_qubits must be in [1, 4096]");
        prof.is_complete = true;
        return;
    }

    if (spec == "line" || spec == "chain") {
        if (prof.n_qubits < 1 || prof.n_qubits > 4096)
            throw std::runtime_error("line n_qubits must be in [1, 4096]");
        for (int u = 0; u + 1 < prof.n_qubits; ++u) {
            prof.edges.push_back({u, u + 1, prof.default_err_2q, prof.default_t_2q_us});
        }
        return;
    }

    if (spec.rfind("grid:", 0) == 0) {
        const auto [R, C] = detail_hw::parse_pair(spec.substr(5), 'x');
        if (static_cast<long long>(R) * static_cast<long long>(C) > 4096LL)
            throw std::runtime_error("grid topology size R*C must be <= 4096 (got " +
                                     std::to_string(R) + "x" + std::to_string(C) + ")");
        prof.n_qubits = R * C;
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                const int u = r * C + c;
                if (c + 1 < C)
                    prof.edges.push_back({u, u + 1, prof.default_err_2q, prof.default_t_2q_us});
                if (r + 1 < R)
                    prof.edges.push_back({u, u + C, prof.default_err_2q, prof.default_t_2q_us});
            }
        }
        return;
    }

    if (spec == "heavy-hex" || spec.rfind("heavy-hex:", 0) == 0) {
        if (spec.size() > 10 && spec[9] == ':') {
            prof.n_qubits = detail_hw::parse_pos_int(spec.substr(10), "topology '" + spec_raw + "'");
        }
        const int target_n = prof.n_qubits;
        if (target_n < 1 || target_n > 4096)
            throw std::runtime_error("heavy-hex size must be in [1, 4096]");

        // Build a sufficiently large IBM heavy-hex lattice:
        // Horizontal rows r=0..R-1, cols c=0..2*C with (r,c)-(r,c+1).
        // Vertical bridge vertex between (r,c) and (r+1,c) when:
        //   r even && c % 4 == 0, or r odd && c % 4 == 2.
        // Every vertex has degree <= 3 and the lattice is connected.
        int R = std::max(4, static_cast<int>(std::sqrt(target_n)) + 3);
        int C = std::max(4, (static_cast<int>(std::sqrt(target_n)) + 4) / 2 + 2);
        auto make_lattice = [&](int rows, int half_cols,
                                std::vector<std::vector<int>>& ladj, int& center_id) {
            const int W = 2 * half_cols + 1;
            const int n_grid = rows * W;
            ladj.assign(static_cast<size_t>(n_grid), {});
            auto add_e = [&](int a, int b) {
                ladj[static_cast<size_t>(a)].push_back(b);
                ladj[static_cast<size_t>(b)].push_back(a);
            };
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c + 1 < W; ++c) {
                    add_e(r * W + c, r * W + c + 1);
                }
            }
            for (int r = 0; r + 1 < rows; ++r) {
                const int rem = (r % 2 == 0) ? 0 : 2;
                for (int c = 0; c < W; ++c) {
                    if (c % 4 == rem) {
                        const int bridge = static_cast<int>(ladj.size());
                        ladj.emplace_back();
                        add_e(r * W + c, bridge);
                        add_e(bridge, (r + 1) * W + c);
                    }
                }
            }
            center_id = (rows / 2) * W + half_cols;
        };

        std::vector<std::vector<int>> ladj;
        int center_id = 0;
        for (;;) {
            make_lattice(R, C, ladj, center_id);
            if (static_cast<int>(ladj.size()) >= target_n) break;
            R += 2;
            C += 2;
        }

        // Extract exact-size connected BFS induced subgraph from center_id.
        std::vector<int> old_to_new(ladj.size(), -1);
        std::vector<int> order;
        order.reserve(static_cast<size_t>(target_n));
        std::queue<int> q;
        old_to_new[static_cast<size_t>(center_id)] = 0;
        order.push_back(center_id);
        q.push(center_id);
        while (!q.empty() && static_cast<int>(order.size()) < target_n) {
            const int u = q.front();
            q.pop();
            for (int v : ladj[static_cast<size_t>(u)]) {
                if (old_to_new[static_cast<size_t>(v)] >= 0) continue;
                old_to_new[static_cast<size_t>(v)] = static_cast<int>(order.size());
                order.push_back(v);
                q.push(v);
                if (static_cast<int>(order.size()) >= target_n) break;
            }
        }
        if (static_cast<int>(order.size()) != target_n)
            throw std::runtime_error("heavy-hex generator failed to reach target size");

        for (int nu = 0; nu < target_n; ++nu) {
            const int ou = order[static_cast<size_t>(nu)];
            for (int ov : ladj[static_cast<size_t>(ou)]) {
                const int nv = old_to_new[static_cast<size_t>(ov)];
                if (nv > nu) {
                    prof.edges.push_back({nu, nv, prof.default_err_2q, prof.default_t_2q_us});
                }
            }
        }
        return;
    }

    if (spec == "qccd-zones" || spec.rfind("qccd-zones:", 0) == 0) {
        int Z = 4, S = 16;
        if (spec.size() > 11 && spec[10] == ':') {
            std::tie(Z, S) = detail_hw::parse_pair(spec.substr(11), 'x');
        }
        if (static_cast<long long>(Z) * static_cast<long long>(S) > 4096LL)
            throw std::runtime_error("qccd-zones topology size Z*S must be <= 4096 (got " +
                                     std::to_string(Z) + "x" + std::to_string(S) + ")");
        prof.n_qubits = Z * S;
        const double sh_err = prof.default_err_2q * 1.25;
        const double sh_t = prof.default_t_2q_us + prof.shuttle_us;
        for (int z = 0; z < Z; ++z) {
            const int base = z * S;
            for (int i = 0; i < S; ++i) {
                for (int j = i + 1; j < S; ++j) {
                    prof.edges.push_back({base + i, base + j,
                                          prof.default_err_2q, prof.default_t_2q_us});
                }
            }
            if (z + 1 < Z) {
                const int nbase = (z + 1) * S;
                for (int i = 0; i < S; ++i) {
                    for (int j = 0; j < S; ++j) {
                        prof.edges.push_back({base + i, nbase + j, sh_err, sh_t});
                    }
                }
            }
        }
        return;
    }

    throw std::runtime_error("unknown topology specification: " + spec_raw);
}

inline DeviceProfile preset_device_profile(const std::string& arch_raw) {
    const std::string arch = detail_hw::to_lower(arch_raw);
    DeviceProfile p;
    p.arch_preset = arch;
    if (arch == "ion-qccd") {
        p.name = "Ion QCCD (4x16 zones)";
        p.n_qubits = 64;
        p.t_prep_us = 50.0;
        p.t_1q_us = 10.0;
        p.default_t_2q_us = 200.0;
        p.shuttle_us = 150.0;
        p.default_t_ro_us = 300.0;
        p.t_link_us = 10.0;
        p.default_t1_us = 1.0e7;
        p.default_t2_us = 1.0e6;
        p.default_err_1q = 1.0e-4;
        p.default_err_2q = 1.5e-3;
        p.default_err_ro = 2.0e-3;
        p.native_cs_ccz = true;
        generate_topology(p, "qccd-zones:4x16");
    } else if (arch == "neutral-atom") {
        p.name = "Neutral atom (8x8 grid)";
        p.n_qubits = 64;
        p.t_prep_us = 100.0;
        p.t_1q_us = 2.0;
        p.default_t_2q_us = 1.0;
        p.shuttle_us = 0.0;
        p.default_t_ro_us = 1000.0;
        p.t_link_us = 10.0;
        p.default_t1_us = 1.0e6;
        p.default_t2_us = 1.0e5;
        p.default_err_1q = 5.0e-4;
        p.default_err_2q = 5.0e-3;
        p.default_err_ro = 5.0e-3;
        p.native_cs_ccz = true;
        generate_topology(p, "grid:8x8");
    } else if (arch == "sc-heavyhex") {
        p.name = "Superconducting Heavy-Hex (65q)";
        p.n_qubits = 65;
        p.t_prep_us = 0.1;
        p.t_1q_us = 0.03;
        p.default_t_2q_us = 0.10;
        p.shuttle_us = 0.0;
        p.default_t_ro_us = 1.0;
        p.t_link_us = 0.2;
        p.default_t1_us = 250.0;
        p.default_t2_us = 150.0;
        p.default_err_1q = 3.0e-4;
        p.default_err_2q = 5.0e-3;
        p.default_err_ro = 1.0e-2;
        p.native_cs_ccz = false;
        generate_topology(p, "heavy-hex:65");
    } else if (arch == "ftqc-lattice") {
        p.name = "Logical FTQC Lattice (d=17, 8x8)";
        p.n_qubits = 64;
        p.t_prep_us = 17.0;
        p.t_1q_us = 17.0;
        p.default_t_2q_us = 34.0;
        p.shuttle_us = 0.0;
        p.default_t_ro_us = 17.0;
        p.t_link_us = 5.0;
        p.default_t1_us = 1.0e7;
        p.default_t2_us = 1.0e7;
        p.default_err_1q = 1.0e-6;
        p.default_err_2q = 1.0e-5;
        p.default_err_ro = 1.0e-5;
        p.native_cs_ccz = true;
        generate_topology(p, "grid:8x8");
    } else {
        throw std::invalid_argument(
            "--target-arch must be ion-qccd, neutral-atom, sc-heavyhex, or ftqc-lattice");
    }
    p.qubits.assign(static_cast<size_t>(p.n_qubits), p.default_qubit());
    p.finalize();
    return p;
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency recursive-descent JSON parser for DeviceProfile.
// ---------------------------------------------------------------------------
namespace detail_json {

struct Val {
    enum class Kind { Null, Bool, Num, Str, Arr, Obj } kind = Kind::Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<Val> arr;
    std::map<std::string, Val> obj;

    bool has(const std::string& k) const {
        return kind == Kind::Obj && obj.find(k) != obj.end();
    }
    const Val& at(const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("JSON missing key: " + k);
        return it->second;
    }
};

class Parser {
    const std::string& src_;
    size_t pos_ = 0;
    int depth_ = 0;
    static constexpr int MAX_DEPTH = 64;

    void ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r'))
            ++pos_;
    }
    char peek() {
        ws();
        if (pos_ >= src_.size()) throw std::runtime_error("JSON unexpected EOF");
        return src_[pos_];
    }
    void expect(char c) {
        if (peek() != c)
            throw std::runtime_error(std::string("JSON expected '") + c + "' at pos " +
                                     std::to_string(pos_));
        ++pos_;
    }
    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    uint32_t parse_hex4() {
        if (pos_ + 4 > src_.size())
            throw std::runtime_error("JSON truncated \\u escape");
        uint32_t cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char h = src_[pos_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
            else throw std::runtime_error("JSON invalid hex in \\u escape");
        }
        return cp;
    }
    std::string parse_str() {
        expect('"');
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("JSON bad escape");
                const char e = src_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u')
                                throw std::runtime_error("JSON unpaired high surrogate \\u escape");
                            pos_ += 2;
                            const uint32_t lo = parse_hex4();
                            if (lo < 0xDC00 || lo > 0xDFFF)
                                throw std::runtime_error("JSON invalid low surrogate \\u escape");
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            throw std::runtime_error("JSON unpaired low surrogate \\u escape");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("JSON unsupported escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }
    double parse_num() {
        ws();
        if (pos_ >= src_.size()) throw std::runtime_error("JSON unexpected EOF in number");
        const char c0 = src_[pos_];
        if (!(c0 == '-' || (c0 >= '0' && c0 <= '9')))
            throw std::runtime_error("JSON invalid number at pos " + std::to_string(pos_));
        const size_t dpos = (c0 == '-') ? (pos_ + 1) : pos_;
        if (dpos < src_.size() && src_[dpos] == '0' && dpos + 1 < src_.size() &&
            (src_[dpos + 1] == 'x' || src_[dpos + 1] == 'X'))
            throw std::runtime_error("JSON hexadecimal number not allowed at pos " + std::to_string(pos_));
        const char* start = src_.c_str() + pos_;
        char* end = nullptr;
        const double v = std::strtod(start, &end);
        if (end == start || !std::isfinite(v))
            throw std::runtime_error("JSON invalid number at pos " + std::to_string(pos_));
        pos_ = static_cast<size_t>(end - src_.c_str());
        return v;
    }

public:
    explicit Parser(const std::string& s) : src_(s) {
        if (src_.size() >= 3 &&
            static_cast<unsigned char>(src_[0]) == 0xEF &&
            static_cast<unsigned char>(src_[1]) == 0xBB &&
            static_cast<unsigned char>(src_[2]) == 0xBF) {
            pos_ = 3;
        }
    }

    Val parse_val() {
        if (++depth_ > MAX_DEPTH)
            throw std::runtime_error("JSON nesting depth exceeds limit (64)");
        struct DepthPop { int& d; ~DepthPop() { --d; } } pop{depth_};
        const char c = peek();
        Val v;
        if (c == '{') {
            ++pos_;
            v.kind = Val::Kind::Obj;
            if (peek() == '}') { ++pos_; return v; }
            for (;;) {
                const std::string key = parse_str();
                expect(':');
                if (v.obj.count(key))
                    throw std::runtime_error("JSON duplicate key: " + key);
                v.obj[key] = parse_val();
                const char sep = peek();
                if (sep == ',') { ++pos_; continue; }
                if (sep == '}') { ++pos_; break; }
                throw std::runtime_error("JSON expected ',' or '}' at pos " + std::to_string(pos_));
            }
            return v;
        }
        if (c == '[') {
            ++pos_;
            v.kind = Val::Kind::Arr;
            if (peek() == ']') { ++pos_; return v; }
            for (;;) {
                v.arr.push_back(parse_val());
                const char sep = peek();
                if (sep == ',') { ++pos_; continue; }
                if (sep == ']') { ++pos_; break; }
                throw std::runtime_error("JSON expected ',' or ']' at pos " + std::to_string(pos_));
            }
            return v;
        }
        if (c == '"') {
            v.kind = Val::Kind::Str;
            v.s = parse_str();
            return v;
        }
        if (src_.compare(pos_, 4, "true") == 0) {
            pos_ += 4; v.kind = Val::Kind::Bool; v.b = true; return v;
        }
        if (src_.compare(pos_, 5, "false") == 0) {
            pos_ += 5; v.kind = Val::Kind::Bool; v.b = false; return v;
        }
        if (src_.compare(pos_, 4, "null") == 0) {
            pos_ += 4; v.kind = Val::Kind::Null; return v;
        }
        v.kind = Val::Kind::Num;
        v.n = parse_num();
        return v;
    }

    void finish() {
        ws();
        if (pos_ != src_.size())
            throw std::runtime_error("JSON trailing characters at pos " + std::to_string(pos_));
    }
};

}  // namespace detail_json

inline DeviceProfile parse_device_profile_json(const std::string& text) {
    detail_json::Parser parser(text);
    const auto root = parser.parse_val();
    parser.finish();
    if (root.kind != detail_json::Val::Kind::Obj)
        throw std::runtime_error("hw profile JSON root must be an object");

    static const std::set<std::string> allowed_root_keys = {
        "name", "arch_preset", "topology", "n_qubits",
        "t_prep_us", "t_1q_us", "t_link_us", "t1_us", "t2_us",
        "err_ro", "t_ro_us", "err_1q", "err_2q", "t_2q_us",
        "shuttle_us", "native_cs_ccz", "qubits", "edges"
    };
    for (const auto& [k, _] : root.obj) {
        if (!allowed_root_keys.count(k))
            throw std::runtime_error("hw profile JSON unknown top-level key: '" + k + "'");
    }

    auto require_exact_int = [](const detail_json::Val& val, const std::string& k) -> int {
        if (val.kind != detail_json::Val::Kind::Num || !std::isfinite(val.n) ||
            std::floor(val.n) != val.n || val.n < -1e9 || val.n > 1e9)
            throw std::runtime_error("hw profile JSON '" + k + "' must be an integer");
        return static_cast<int>(std::llround(val.n));
    };

    DeviceProfile p;
    auto get_str = [&](const char* k, std::string& dst) {
        if (!root.has(k)) return;
        if (root.at(k).kind != detail_json::Val::Kind::Str)
            throw std::runtime_error(std::string("hw profile JSON '") + k + "' must be a string");
        dst = root.at(k).s;
    };
    auto get_num = [&](const char* k, double& dst) {
        if (!root.has(k)) return;
        if (root.at(k).kind != detail_json::Val::Kind::Num || !std::isfinite(root.at(k).n))
            throw std::runtime_error(std::string("hw profile JSON '") + k + "' must be a finite number");
        dst = root.at(k).n;
    };
    auto get_bool = [&](const char* k, bool& dst) {
        if (!root.has(k)) return;
        if (root.at(k).kind != detail_json::Val::Kind::Bool)
            throw std::runtime_error(std::string("hw profile JSON '") + k + "' must be a boolean");
        dst = root.at(k).b;
    };

    get_str("name", p.name);
    get_str("arch_preset", p.arch_preset);
    int explicit_nq = -1;
    if (root.has("n_qubits")) {
        explicit_nq = require_exact_int(root.at("n_qubits"), "n_qubits");
        if (explicit_nq < 1 || explicit_nq > 4096)
            throw std::runtime_error("hw profile JSON 'n_qubits' must be in [1, 4096]");
        p.n_qubits = explicit_nq;
    }

    get_num("t_prep_us", p.t_prep_us);
    get_num("t_1q_us", p.t_1q_us);
    get_num("t_link_us", p.t_link_us);
    get_num("t1_us", p.default_t1_us);
    get_num("t2_us", p.default_t2_us);
    get_num("err_ro", p.default_err_ro);
    get_num("t_ro_us", p.default_t_ro_us);
    get_num("err_1q", p.default_err_1q);
    get_num("err_2q", p.default_err_2q);
    get_num("t_2q_us", p.default_t_2q_us);
    get_num("shuttle_us", p.shuttle_us);
    get_bool("native_cs_ccz", p.native_cs_ccz);

    std::string topo;
    get_str("topology", topo);
    const std::string topo_lc = detail_hw::to_lower(topo);
    const bool generated_topo = (!topo_lc.empty() && topo_lc != "custom");
    if (generated_topo) {
        generate_topology(p, topo);
        if (explicit_nq >= 0 && p.n_qubits != explicit_nq)
            throw std::runtime_error("hw profile JSON 'n_qubits' (" + std::to_string(explicit_nq) +
                                     ") disagrees with topology '" + topo + "' (" +
                                     std::to_string(p.n_qubits) + ")");
    } else {
        p.topology = topo_lc.empty() ? "custom" : topo_lc;
    }

    p.qubits.assign(static_cast<size_t>(p.n_qubits), p.default_qubit());

    if (root.has("qubits")) {
        const auto& qa = root.at("qubits");
        if (qa.kind != detail_json::Val::Kind::Arr)
            throw std::runtime_error("hw profile JSON 'qubits' must be an array");
        static const std::set<std::string> allowed_q_keys = {
            "id", "t1_us", "t2_us", "err_ro", "t_ro_us", "err_1q"
        };
        std::set<int> seen_qids;
        for (size_t i = 0; i < qa.arr.size(); ++i) {
            const auto& qo = qa.arr[i];
            if (qo.kind != detail_json::Val::Kind::Obj)
                throw std::runtime_error("hw profile JSON qubit entry must be an object");
            for (const auto& [k, _] : qo.obj) {
                if (!allowed_q_keys.count(k))
                    throw std::runtime_error("hw profile JSON unknown qubit key: '" + k + "'");
            }
            const int id = qo.has("id") ? require_exact_int(qo.at("id"), "qubits[].id")
                                        : static_cast<int>(i);
            if (id < 0 || id >= p.n_qubits)
                throw std::runtime_error("hw profile JSON qubit id out of range: " +
                                         std::to_string(id));
            if (!seen_qids.insert(id).second)
                throw std::runtime_error("hw profile JSON duplicate qubit id: " +
                                         std::to_string(id));
            QubitSpec& qs = p.qubits[static_cast<size_t>(id)];
            auto qnum = [&](const char* k, double& dst) {
                if (!qo.has(k)) return;
                if (qo.at(k).kind != detail_json::Val::Kind::Num || !std::isfinite(qo.at(k).n))
                    throw std::runtime_error(std::string("hw profile JSON qubits[].") + k + " must be a number");
                dst = qo.at(k).n;
            };
            qnum("t1_us", qs.t1_us);
            qnum("t2_us", qs.t2_us);
            qnum("err_ro", qs.err_ro);
            qnum("t_ro_us", qs.t_ro_us);
            qnum("err_1q", qs.err_1q);
        }
    }

    if (root.has("edges")) {
        const auto& ea = root.at("edges");
        if (ea.kind != detail_json::Val::Kind::Arr)
            throw std::runtime_error("hw profile JSON 'edges' must be an array");
        std::set<std::pair<int, int>> existing_edges;
        if (generated_topo && !p.is_complete) {
            for (const auto& ge : p.edges) {
                existing_edges.insert({std::min(ge.u, ge.v), std::max(ge.u, ge.v)});
            }
        }
        std::set<std::pair<int, int>> seen_json_edges;
        static const std::set<std::string> allowed_e_keys = {"u", "v", "err_2q", "t_2q_us"};
        for (const auto& eo : ea.arr) {
            EdgeSpec e;
            e.err_2q = p.default_err_2q;
            e.t_2q_us = p.default_t_2q_us;
            if (eo.kind == detail_json::Val::Kind::Arr) {
                if (eo.arr.size() != 2)
                    throw std::runtime_error("hw profile JSON edge array entry must have exactly 2 elements [u,v]");
                e.u = require_exact_int(eo.arr[0], "edges[][0]");
                e.v = require_exact_int(eo.arr[1], "edges[][1]");
            } else if (eo.kind == detail_json::Val::Kind::Obj) {
                for (const auto& [k, _] : eo.obj) {
                    if (!allowed_e_keys.count(k))
                        throw std::runtime_error("hw profile JSON unknown edge key: '" + k + "'");
                }
                e.u = require_exact_int(eo.at("u"), "edges[].u");
                e.v = require_exact_int(eo.at("v"), "edges[].v");
                if (eo.has("err_2q")) {
                    if (eo.at("err_2q").kind != detail_json::Val::Kind::Num || !std::isfinite(eo.at("err_2q").n))
                        throw std::runtime_error("hw profile JSON edges[].err_2q must be a number");
                    e.err_2q = eo.at("err_2q").n;
                }
                if (eo.has("t_2q_us")) {
                    if (eo.at("t_2q_us").kind != detail_json::Val::Kind::Num || !std::isfinite(eo.at("t_2q_us").n))
                        throw std::runtime_error("hw profile JSON edges[].t_2q_us must be a number");
                    e.t_2q_us = eo.at("t_2q_us").n;
                }
            } else {
                throw std::runtime_error("hw profile JSON edge entry must be [u,v] or object");
            }
            if (e.u < 0 || e.u >= p.n_qubits || e.v < 0 || e.v >= p.n_qubits)
                throw std::runtime_error("hw profile JSON edge vertex out of range");
            if (e.u == e.v)
                throw std::runtime_error("hw profile JSON self-loop edge (" +
                                         std::to_string(e.u) + "," + std::to_string(e.v) + ")");
            const std::pair<int, int> key{std::min(e.u, e.v), std::max(e.u, e.v)};
            if (!seen_json_edges.insert(key).second)
                throw std::runtime_error("hw profile JSON duplicate edge (" +
                                         std::to_string(e.u) + "," + std::to_string(e.v) + ")");
            if (generated_topo && !p.is_complete) {
                if (!existing_edges.count(key)) {
                    throw std::runtime_error(
                        "hw profile JSON edge override (" + std::to_string(e.u) + "," +
                        std::to_string(e.v) + ") does not exist in generated topology '" + topo + "'");
                }
            }
            p.edges.push_back(e);
        }
    }

    p.finalize();
    return p;
}

inline DeviceProfile load_device_profile_json(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open hardware profile JSON: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_device_profile_json(ss.str());
}

}  // namespace hw
