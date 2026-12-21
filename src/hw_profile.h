// hw_profile.h — Declarative hardware profile, topology generators, zero-dep
// JSON loader, and built-in architecture presets for PBC-MinMem (Session 3).
//
// Everything lives in namespace hw to avoid clashing with HardwareProfile in
// src/hw_report.h.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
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
    double t_link_us = 0.5;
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
    std::vector<std::vector<std::pair<int, int>>> adj; // u -> {(v, edge_idx)}
    std::vector<int> hop_dist;                         // n*n flattened
    std::vector<double> err_dist;                      // n*n flattened
    std::vector<int> next_hop;                         // n*n flattened

    static double edge_weight(const EdgeSpec& e) {
        return std::max(1e-9, e.err_2q) + 1e-6 * e.t_2q_us + 1e-7;
    }

    QubitSpec default_qubit() const {
        return {default_t1_us, default_t2_us, default_err_ro, default_t_ro_us, default_err_1q};
    }

    void finalize() {
        if (n_qubits < 1)
            throw std::runtime_error("hw::DeviceProfile: n_qubits must be >= 1");

        // Ensure qubits vector is sized and populated with defaults where unset.
        if (static_cast<int>(qubits.size()) < n_qubits) {
            const size_t old = qubits.size();
            qubits.resize(static_cast<size_t>(n_qubits), default_qubit());
            for (size_t i = old; i < qubits.size(); ++i) qubits[i] = default_qubit();
        } else if (static_cast<int>(qubits.size()) > n_qubits) {
            throw std::runtime_error("hw::DeviceProfile: qubit override index exceeds n_qubits");
        }

        // Deduplicate undirected edges (last write wins so JSON overrides apply cleanly).
        std::map<std::pair<int, int>, EdgeSpec> dedup;
        for (const auto& raw : edges) {
            if (raw.u < 0 || raw.u >= n_qubits || raw.v < 0 || raw.v >= n_qubits)
                throw std::runtime_error("hw::DeviceProfile: edge endpoint out of range");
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
    }

    int hop(int u, int v) const {
        return hop_dist[static_cast<size_t>(u) * n_qubits + static_cast<size_t>(v)];
    }

    double edge_cost(int u, int v) const {
        return err_dist[static_cast<size_t>(u) * n_qubits + static_cast<size_t>(v)];
    }

    const EdgeSpec* find_edge(int u, int v) const {
        for (const auto& [nb, ei] : adj[static_cast<size_t>(u)]) {
            if (nb == v) return &edges[static_cast<size_t>(ei)];
        }
        return nullptr;
    }

    bool is_connected() const {
        if (n_qubits <= 1) return true;
        for (int v = 0; v < n_qubits; ++v) {
            if (hop(0, v) >= 1000000000) return false;
        }
        return true;
    }

    double mean_degree() const {
        if (n_qubits == 0) return 0.0;
        return (2.0 * static_cast<double>(edges.size())) / static_cast<double>(n_qubits);
    }

    int max_degree() const {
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

inline std::pair<int, int> parse_pair(const std::string& s, char sep) {
    const auto pos = s.find(sep);
    if (pos == std::string::npos)
        throw std::runtime_error("invalid pair specification: " + s);
    const int a = std::stoi(s.substr(0, pos));
    const int b = std::stoi(s.substr(pos + 1));
    if (a < 1 || b < 1)
        throw std::runtime_error("pair dimensions must be >= 1: " + s);
    return {a, b};
}

}  // namespace detail_hw

inline void generate_topology(DeviceProfile& prof, const std::string& spec_raw) {
    const std::string spec = detail_hw::to_lower(spec_raw);
    prof.topology = spec;
    prof.edges.clear();

    if (spec == "all-to-all" || spec == "complete") {
        for (int u = 0; u < prof.n_qubits; ++u) {
            for (int v = u + 1; v < prof.n_qubits; ++v) {
                prof.edges.push_back({u, v, prof.default_err_2q, prof.default_t_2q_us});
            }
        }
        return;
    }

    if (spec == "line" || spec == "chain") {
        for (int u = 0; u + 1 < prof.n_qubits; ++u) {
            prof.edges.push_back({u, u + 1, prof.default_err_2q, prof.default_t_2q_us});
        }
        return;
    }

    if (spec.rfind("grid:", 0) == 0) {
        const auto [R, C] = detail_hw::parse_pair(spec.substr(5), 'x');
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
            prof.n_qubits = std::stoi(spec.substr(10));
        }
        const int target_n = prof.n_qubits;
        if (target_n < 1)
            throw std::runtime_error("heavy-hex size must be >= 1");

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
        p.t_link_us = 0.5;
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
        const char* start = src_.c_str() + pos_;
        char* end = nullptr;
        const double v = std::strtod(start, &end);
        if (end == start)
            throw std::runtime_error("JSON invalid number at pos " + std::to_string(pos_));
        pos_ = static_cast<size_t>(end - src_.c_str());
        return v;
    }

public:
    explicit Parser(const std::string& s) : src_(s) {}

    Val parse_val() {
        const char c = peek();
        Val v;
        if (c == '{') {
            ++pos_;
            v.kind = Val::Kind::Obj;
            if (peek() == '}') { ++pos_; return v; }
            for (;;) {
                const std::string key = parse_str();
                expect(':');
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

    DeviceProfile p;
    auto get_str = [&](const char* k, std::string& dst) {
        if (root.has(k) && root.at(k).kind == detail_json::Val::Kind::Str) dst = root.at(k).s;
    };
    auto get_num = [&](const char* k, double& dst) {
        if (root.has(k) && root.at(k).kind == detail_json::Val::Kind::Num) dst = root.at(k).n;
    };
    auto get_bool = [&](const char* k, bool& dst) {
        if (root.has(k) && root.at(k).kind == detail_json::Val::Kind::Bool) dst = root.at(k).b;
    };

    get_str("name", p.name);
    get_str("arch_preset", p.arch_preset);
    if (root.has("n_qubits") && root.at("n_qubits").kind == detail_json::Val::Kind::Num)
        p.n_qubits = static_cast<int>(std::llround(root.at("n_qubits").n));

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
    if (!topo_lc.empty() && topo_lc != "custom") {
        generate_topology(p, topo);
    } else {
        p.topology = topo_lc.empty() ? "custom" : topo_lc;
    }

    p.qubits.assign(static_cast<size_t>(p.n_qubits), p.default_qubit());

    if (root.has("qubits")) {
        const auto& qa = root.at("qubits");
        if (qa.kind != detail_json::Val::Kind::Arr)
            throw std::runtime_error("hw profile JSON 'qubits' must be an array");
        for (size_t i = 0; i < qa.arr.size(); ++i) {
            const auto& qo = qa.arr[i];
            if (qo.kind != detail_json::Val::Kind::Obj)
                throw std::runtime_error("hw profile JSON qubit entry must be an object");
            const int id = qo.has("id") ? static_cast<int>(std::llround(qo.at("id").n))
                                        : static_cast<int>(i);
            if (id < 0 || id >= p.n_qubits)
                throw std::runtime_error("hw profile JSON qubit id out of range: " +
                                         std::to_string(id));
            QubitSpec& qs = p.qubits[static_cast<size_t>(id)];
            if (qo.has("t1_us")) qs.t1_us = qo.at("t1_us").n;
            if (qo.has("t2_us")) qs.t2_us = qo.at("t2_us").n;
            if (qo.has("err_ro")) qs.err_ro = qo.at("err_ro").n;
            if (qo.has("t_ro_us")) qs.t_ro_us = qo.at("t_ro_us").n;
            if (qo.has("err_1q")) qs.err_1q = qo.at("err_1q").n;
        }
    }

    if (root.has("edges")) {
        const auto& ea = root.at("edges");
        if (ea.kind != detail_json::Val::Kind::Arr)
            throw std::runtime_error("hw profile JSON 'edges' must be an array");
        for (const auto& eo : ea.arr) {
            EdgeSpec e;
            e.err_2q = p.default_err_2q;
            e.t_2q_us = p.default_t_2q_us;
            if (eo.kind == detail_json::Val::Kind::Arr && eo.arr.size() >= 2) {
                e.u = static_cast<int>(std::llround(eo.arr[0].n));
                e.v = static_cast<int>(std::llround(eo.arr[1].n));
            } else if (eo.kind == detail_json::Val::Kind::Obj) {
                e.u = static_cast<int>(std::llround(eo.at("u").n));
                e.v = static_cast<int>(std::llround(eo.at("v").n));
                if (eo.has("err_2q")) e.err_2q = eo.at("err_2q").n;
                if (eo.has("t_2q_us")) e.t_2q_us = eo.at("t_2q_us").n;
            } else {
                throw std::runtime_error("hw profile JSON edge entry must be [u,v] or object");
            }
            if (e.u < 0 || e.u >= p.n_qubits || e.v < 0 || e.v >= p.n_qubits)
                throw std::runtime_error("hw profile JSON edge vertex out of range");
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
