// Multi-class correctness & regression test for iterated aux-free cascade in free_group_pass.
//
// Default mode (no args):
//   Tests legacy (iter_free_merge_mode=0) vs raw cascade (2) vs guarded default (1) across:
//     1. 80 random Clifford+T circuits (n in {2,3,4,5}, t in {6,10,16}, full & partial readout)
//     2. 25 random Clifford+T+CS+CCZ mixed-block circuits (n in {3,4,5})
//     3. 20 continuous-angle rz(theta) RUS circuits (dyadic & non-dyadic, n in {2,3,4})
//     4. 30 small U O U^dag OTOC-like Clifford+T circuits (n in {4,5,6})
//   Verifies exact statevector law (TVD < 1e-11) across modes 1..4 and complete_mode {0, 3},
//   and asserts strict monotone non-regression for guarded default (mode 1) vs legacy (0).
//
// Audit mode:
//   ./build/test_iter_free_merge --audit <file.qasm> [--complete-readouts joint|xyz|z|off] [--mode M]
//   Emits one JSON line comparing legacy (0), raw cascade (2), and guarded default (1).

#include "../src/pbc_compiler.h"
#include "../src/qasm_parser.h"
#include "../src/rot_reduce.h"
#include "../src/statevector.h"
#include "../src/t_opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool sw(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

std::vector<int> brackets(const std::string& line) {
    std::vector<int> out;
    size_t p = 0;
    while ((p = line.find('[', p)) != std::string::npos) {
        const size_t r = line.find(']', p);
        out.push_back(std::stoi(line.substr(p + 1, r - p - 1)));
        p = r;
    }
    return out;
}

void diag_phase(Statevector& sv, const std::vector<int>& qs, std::complex<double> ph) {
    int mask = 0;
    for (int q : qs) mask |= (1 << q);
    for (int i = 0; i < sv.dim(); ++i)
        if ((i & mask) == mask) sv.amps[i] *= ph;
}

using Law = std::map<std::string, double>;

Law law_of(const Statevector& sv, const std::vector<int>& measured) {
    Law L;
    for (int i = 0; i < sv.dim(); ++i) {
        const double p = std::norm(sv.amps[i]);
        if (p < 1e-14) continue;
        std::string key;
        key.reserve(measured.size());
        for (int m : measured) key += ((i >> m) & 1) ? '1' : '0';
        L[key] += p;
    }
    return L;
}

double tvd(const Law& a, const Law& b) {
    std::set<std::string> keys;
    for (const auto& [k, _] : a) keys.insert(k);
    for (const auto& [k, _] : b) keys.insert(k);
    double d = 0.0;
    for (const auto& k : keys) {
        const auto ia = a.find(k), ib = b.find(k);
        d += std::fabs((ia == a.end() ? 0.0 : ia->second) - (ib == b.end() ? 0.0 : ib->second));
    }
    return 0.5 * d;
}

// Exact branching statevector evaluator for gadget-free circuits with c_aux conditions.
Law lines_law(const std::vector<std::string>& lines, int nd) {
    struct Br { Statevector sv; std::map<std::string, int> bits; };
    std::vector<Br> brs{{Statevector(nd), {}}};
    std::map<int, int> pending;
    std::vector<int> measured;
    const std::complex<double> I1(0.0, 1.0);

    for (const auto& raw : lines) {
        if (sw(raw, "OPENQASM") || sw(raw, "include") || sw(raw, "qreg") ||
            sw(raw, "creg") || sw(raw, "barrier"))
            continue;
        std::string body = raw;
        std::vector<std::string> keys;
        if (sw(raw, "if(")) {
            size_t gp = 0;
            keys = parse_if_condition(raw, &gp);
            for (const auto& k : keys)
                if (!sw(k, "c_aux[")) throw std::logic_error("lines_law: unexpected cond " + k);
            body = raw.substr(gp);
        }
        const auto o = brackets(body);
        if (sw(body, "measure ")) {
            if (!keys.empty()) throw std::logic_error("lines_law: conditioned measure");
            if (body.find("c_stab[") != std::string::npos) {
                measured.push_back(o[0]);
                continue;
            }
            const std::string key = "c_aux[" + std::to_string(o[1]) + "]";
            const int mask = pending.count(o[0]) ? pending[o[0]] : 0;
            pending.erase(o[0]);
            std::vector<Br> next;
            for (auto& b : brs) {
                for (int z = 0; z < 2; ++z) {
                    Br c = b;
                    double nrm = 0.0;
                    for (int i = 0; i < c.sv.dim(); ++i) {
                        if ((__builtin_popcount(i & mask) & 1) != z) c.sv.amps[i] = 0.0;
                        nrm += std::norm(c.sv.amps[i]);
                    }
                    if (nrm < 1e-16) continue;
                    c.bits[key] = z;
                    next.push_back(std::move(c));
                }
            }
            brs = std::move(next);
            continue;
        }
        if (sw(body, "cx ") && o[1] >= nd) {
            if (o[0] >= nd || !keys.empty()) throw std::logic_error("lines_law: aux misuse");
            pending[o[1]] ^= (1 << o[0]);
            continue;
        }
        for (auto& b : brs) {
            bool on = true;
            for (const auto& k : keys) on = on && b.bits.count(k) && b.bits.at(k) == 1;
            if (!on) continue;
            if (sw(body, "h ")) b.sv.h(o[0]);
            else if (sw(body, "s ")) b.sv.s(o[0]);
            else if (sw(body, "tdg ")) b.sv.tdg(o[0]);
            else if (sw(body, "t ")) b.sv.t(o[0]);
            else if (sw(body, "cx ")) b.sv.cx(o[0], o[1]);
            else if (sw(body, "csdg ")) diag_phase(b.sv, {o[0], o[1]}, -I1);
            else if (sw(body, "cs ")) diag_phase(b.sv, {o[0], o[1]}, I1);
            else if (sw(body, "ccz ")) diag_phase(b.sv, {o[0], o[1], o[2]}, -1.0);
            else if (sw(body, "rz(")) diag_phase(b.sv, {o[0]}, std::polar(1.0, std::stod(body.substr(3))));
            else throw std::logic_error("lines_law: unknown line " + body);
        }
    }
    if (!pending.empty()) throw std::logic_error("lines_law: dangling aux parity");
    Law L;
    for (const auto& b : brs)
        for (const auto& [k, v] : law_of(b.sv, measured)) L[k] += v;
    return L;
}

std::string build_qasm(int n, const std::vector<std::string>& body, const std::vector<int>& meas) {
    std::ostringstream ss;
    ss << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    ss << "qreg q[" << n << "];\ncreg c[" << meas.size() << "];\n";
    for (const auto& g : body) ss << g << ";\n";
    for (size_t i = 0; i < meas.size(); ++i)
        ss << "measure q[" << meas[i] << "] -> c[" << i << "];\n";
    return ss.str();
}

VerifyResult parse_qasm_str(const std::string& dir, const std::string& stem, const std::string& qasm) {
    std::filesystem::create_directories(dir);
    std::ofstream f(dir + stem + ".qasm");
    f << qasm;
    f.close();
    return QuCirc(dir, stem).verify_input_circuit();
}

struct StatsJson {
    GroupPassStats st;
    double ms = 0.0;
};

StatsJson run_variant(const VerifyResult& v, int iter_mode, int mode, int cmode, std::vector<std::string>* out_lines = nullptr) {
    std::vector<std::string> lines = v.circuit_list;
    int tc = v.t_count;
    optimize_t_count(lines, tc);
    const int saved = iter_free_merge_mode();
    iter_free_merge_mode() = iter_mode;
    const auto t0 = std::chrono::steady_clock::now();
    GroupPassStats st = free_group_pass(lines, v.q_count, mode, cmode);
    const auto t1 = std::chrono::steady_clock::now();
    iter_free_merge_mode() = saved;
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_lines) *out_lines = std::move(lines);
    return {st, ms};
}

int run_audit(int argc, char** argv) {
    std::string path;
    int cmode = 3;  // joint default
    int mode = 4;   // reorder default
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--complete-readouts" && i + 1 < argc) {
            std::string c = argv[++i];
            if (c == "off") cmode = 0;
            else if (c == "z") cmode = 1;
            else if (c == "xyz") cmode = 2;
            else if (c == "joint") cmode = 3;
            else { std::cerr << "Invalid --complete-readouts: " << c << "\n"; return 2; }
        } else if (a == "--mode" && i + 1 < argc) {
            mode = std::stoi(argv[++i]);
        } else if (path.empty()) {
            path = a;
        }
    }
    if (path.empty()) { std::cerr << "Usage: --audit <file.qasm> [--complete-readouts joint|xyz|z|off] [--mode 1..4]\n"; return 2; }
    std::filesystem::path p(path);
    std::string dir = p.parent_path().empty() ? "./" : (p.parent_path().string() + "/");
    std::string stem = p.stem().string();
    const VerifyResult v = QuCirc(dir, stem).verify_input_circuit();

    const StatsJson r0 = run_variant(v, 0, mode, cmode);
    const StatsJson r2 = run_variant(v, 2, mode, cmode);
    const StatsJson r1 = run_variant(v, 1, mode, cmode);

    auto emit = [](const char* k, const StatsJson& r) {
        std::cout << "\"" << k << "\":{"
                  << "\"ran\":" << r.st.ran
                  << ",\"magic_in\":" << r.st.magic_in
                  << ",\"magic_out\":" << r.st.magic_out
                  << ",\"rot_in\":" << r.st.rot_in
                  << ",\"rot_out\":" << r.st.rot_out
                  << ",\"cut_before\":" << r.st.cut_before
                  << ",\"cut_after\":" << r.st.cut_after
                  << ",\"n_aux\":" << r.st.n_aux
                  << ",\"n_early\":" << r.st.n_early
                  << ",\"n_completed\":" << r.st.n_completed
                  << ",\"merged\":" << r.st.merged
                  << ",\"deleted_t\":" << r.st.deleted_t
                  << ",\"blocks_deleted\":" << r.st.blocks_deleted
                  << ",\"blocks_reduced\":" << r.st.blocks_reduced
                  << ",\"sweeps\":" << r.st.sweeps
                  << ",\"ms\":" << r.ms
                  << "}";
    };

    std::cout << "{\"circuit\":\"" << path << "\",\"n\":" << v.q_count
              << ",\"mode\":" << mode << ",\"complete\":" << cmode << ",";
    emit("legacy", r0); std::cout << ",";
    emit("raw", r2); std::cout << ",";
    emit("guarded", r1);
    std::cout << "}\n";
    return 0;
}

std::string inv_gate(const std::string& g) {
    if (sw(g, "tdg ")) return "t " + g.substr(4);
    if (sw(g, "t ")) return "tdg " + g.substr(2);
    if (sw(g, "sdg ")) return "s " + g.substr(4);
    if (sw(g, "s ")) return "sdg " + g.substr(2);
    return g;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--audit") {
        return run_audit(argc, argv);
    }

    const std::string tmpdir = "build/test_dirs/test_iter_free_merge/";
    std::mt19937 rng(20261222);

    struct ClassStats {
        int total = 0;
        int checked_runs = 0;
        int raw_better_magic = 0;
        int raw_worse_magic = 0;
        int raw_worse_cut = 0;
        int guarded_worse = 0;
        double max_tvd = 0.0;
    };

    auto test_circuit = [&](const std::string& label, int n, const std::vector<std::string>& body,
                            const std::vector<int>& meas, ClassStats& cs, bool check_tvd,
                            const std::vector<int>& modes, const std::vector<int>& cmodes) {
        const VerifyResult v = parse_qasm_str(tmpdir, "tmp_iter", build_qasm(n, body, meas));
        Law exact;
        if (check_tvd) {
            std::vector<std::string> base = v.circuit_list;
            exact = lines_law(base, n);
        }
        ++cs.total;
        bool any_raw_better = false, any_raw_worse_m = false, any_raw_worse_c = false;
        for (int mode : modes) {
            for (int cmode : cmodes) {
                if (mode < 3 && cmode != 0) continue;
                std::vector<std::string> l0, l1, l2;
                const StatsJson r0 = run_variant(v, 0, mode, cmode, &l0);
                const StatsJson r2 = run_variant(v, 2, mode, cmode, &l2);
                const StatsJson r1 = run_variant(v, 1, mode, cmode, &l1);
                ++cs.checked_runs;

                if (check_tvd) {
                    const double e0 = tvd(exact, lines_law(l0, n));
                    const double e1 = tvd(exact, lines_law(l1, n));
                    const double e2 = tvd(exact, lines_law(l2, n));
                    const double em = std::max({e0, e1, e2});
                    cs.max_tvd = std::max(cs.max_tvd, em);
                    if (em > 1e-11) {
                        std::cerr << "FAIL TVD on " << label << " mode=" << mode
                                  << " cmode=" << cmode << ": e0=" << e0
                                  << " e1=" << e1 << " e2=" << e2 << "\n";
                        return 1;
                    }
                }

                if (r0.st.ran && r2.st.ran) {
                    if (r2.st.rot_out < r0.st.rot_out ||
                        (r2.st.rot_out == r0.st.rot_out && r2.st.magic_out < r0.st.magic_out))
                        any_raw_better = true;
                    if (r2.st.rot_out > r0.st.rot_out ||
                        (r2.st.rot_out == r0.st.rot_out && r2.st.magic_out > r0.st.magic_out))
                        any_raw_worse_m = true;
                    else if (r2.st.rot_out == r0.st.rot_out && r2.st.magic_out == r0.st.magic_out &&
                             mode >= 3 && r2.st.cut_after > r0.st.cut_after)
                        any_raw_worse_c = true;
                }
                if (r0.st.ran && r1.st.ran) {
                    const bool bad =
                        (r1.st.rot_out > r0.st.rot_out) ||
                        (r1.st.rot_out == r0.st.rot_out && r1.st.magic_out > r0.st.magic_out) ||
                        (r1.st.rot_out == r0.st.rot_out && r1.st.magic_out == r0.st.magic_out &&
                         mode >= 3 && r1.st.cut_after > r0.st.cut_after);
                    if (bad) {
                        ++cs.guarded_worse;
                        std::cerr << "FAIL monotone guard on " << label << " mode=" << mode
                                  << " cmode=" << cmode << ": r1=(r=" << r1.st.rot_out << ",m=" << r1.st.magic_out << ",c=" << r1.st.cut_after
                                  << ") r0=(r=" << r0.st.rot_out << ",m=" << r0.st.magic_out << ",c=" << r0.st.cut_after << ")\n";
                        return 1;
                    }
                }
            }
        }
        if (any_raw_better) ++cs.raw_better_magic;
        if (any_raw_worse_m) ++cs.raw_worse_magic;
        if (any_raw_worse_c) ++cs.raw_worse_cut;
        return 0;
    };

    auto pick_meas = [&](int n, bool partial) -> std::vector<int> {
        std::vector<int> q(n);
        for (int i = 0; i < n; ++i) q[i] = i;
        if (!partial) return q;
        std::shuffle(q.begin(), q.end(), rng);
        int m = 1 + static_cast<int>(rng() % n);
        q.resize(m);
        std::sort(q.begin(), q.end());
        return q;
    };

    auto rand_t_body = [&](int n, int t_cnt) -> std::vector<std::string> {
        std::vector<std::string> body;
        int t_left = t_cnt;
        while (t_left > 0) {
            int g = static_cast<int>(rng() % 6);
            int a = static_cast<int>(rng() % n);
            if (g == 0) body.push_back("h q[" + std::to_string(a) + "]");
            else if (g == 1) body.push_back("s q[" + std::to_string(a) + "]");
            else if (g == 2 && n >= 2) {
                int b = static_cast<int>(rng() % (n - 1));
                if (b >= a) ++b;
                body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "]");
            } else {
                body.push_back((rng() & 1) ? ("t q[" + std::to_string(a) + "]")
                                           : ("tdg q[" + std::to_string(a) + "]"));
                --t_left;
            }
        }
        return body;
    };

    std::printf("=== test_iter_free_merge: multi-class correctness & regression ===\n");
    ClassStats s_ct, s_mix, s_rz, s_otoc;

    // 1. 80 random Clifford+T circuits (n in {2,3,4,5}, t in {6,10,16}, full & partial)
    for (int i = 0; i < 80; ++i) {
        const int n = std::vector<int>{2, 3, 4, 5}[i % 4];
        const int t = std::vector<int>{6, 10, 16}[(i / 4) % 3];
        const auto body = rand_t_body(n, t);
        const auto meas = pick_meas(n, (i % 2) == 1);
        const bool chk = (n <= 4 && t <= 10);
        if (test_circuit("ct_" + std::to_string(i), n, body, meas, s_ct, chk, {1, 2, 3, 4}, {0, 3})) return 1;
    }

    // 2. 25 random Clifford+T+CS+CCZ mixed-block circuits (n in {3,4,5})
    for (int i = 0; i < 25; ++i) {
        const int n = std::vector<int>{3, 4, 5}[i % 3];
        std::vector<std::string> body;
        const int steps = 8 + static_cast<int>(rng() % 10);
        for (int s = 0; s < steps; ++s) {
            int g = static_cast<int>(rng() % 9);
            int a = static_cast<int>(rng() % n);
            if (g == 0) body.push_back("h q[" + std::to_string(a) + "]");
            else if (g == 1) body.push_back("s q[" + std::to_string(a) + "]");
            else if (g == 2) {
                int b = static_cast<int>(rng() % (n - 1));
                if (b >= a) ++b;
                body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "]");
            } else if (g == 3 || g == 4) {
                body.push_back((rng() & 1) ? ("t q[" + std::to_string(a) + "]")
                                           : ("tdg q[" + std::to_string(a) + "]"));
            } else if (g == 5 || g == 6) {
                int b = static_cast<int>(rng() % (n - 1));
                if (b >= a) ++b;
                body.push_back(((rng() & 1) ? "cs q[" : "csdg q[") + std::to_string(a) + "],q[" + std::to_string(b) + "]");
            } else {
                std::vector<int> qs(n);
                for (int k = 0; k < n; ++k) qs[k] = k;
                std::shuffle(qs.begin(), qs.end(), rng);
                body.push_back("ccz q[" + std::to_string(qs[0]) + "],q[" + std::to_string(qs[1]) + "],q[" + std::to_string(qs[2]) + "]");
            }
        }
        const auto meas = pick_meas(n, (i % 2) == 1);
        const bool chk = (n <= 4);
        if (test_circuit("mix_" + std::to_string(i), n, body, meas, s_mix, chk, {2, 3, 4}, {0, 3})) return 1;
    }

    // 3. 20 continuous-angle rz(theta) RUS circuits (dyadic & non-dyadic, n in {2,3,4})
    const std::vector<std::string> angles = {"0.3141592653589793", "0.5", "1.23456789", "0.39269908169872414", "0.7853981633974483"};
    for (int i = 0; i < 20; ++i) {
        const int n = std::vector<int>{2, 3, 4}[i % 3];
        std::vector<std::string> body;
        for (int s = 0; s < 10; ++s) {
            int g = static_cast<int>(rng() % 6);
            int a = static_cast<int>(rng() % n);
            if (g == 0) body.push_back("h q[" + std::to_string(a) + "]");
            else if (g == 1) body.push_back("s q[" + std::to_string(a) + "]");
            else if (g == 2) {
                int b = static_cast<int>(rng() % (n - 1));
                if (b >= a) ++b;
                body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "]");
            } else if (g == 3) {
                body.push_back((rng() & 1) ? ("t q[" + std::to_string(a) + "]")
                                           : ("tdg q[" + std::to_string(a) + "]"));
            } else {
                const auto& ang = angles[rng() % angles.size()];
                body.push_back("rz(" + ang + ") q[" + std::to_string(a) + "]");
            }
        }
        const auto meas = pick_meas(n, (i % 2) == 1);
        if (test_circuit("rz_" + std::to_string(i), n, body, meas, s_rz, true, {2, 3, 4}, {0, 3})) return 1;
    }

    // 4. 30 small U * X_b * U^dag OTOC-like Clifford+T circuits (n in {4,5,6})
    for (int i = 0; i < 30; ++i) {
        const int n = std::vector<int>{4, 5, 6}[i % 3];
        std::vector<std::string> u;
        const int u_len = 14 + static_cast<int>(rng() % 10);
        for (int s = 0; s < u_len; ++s) {
            int g = static_cast<int>(rng() % 6);
            int a = static_cast<int>(rng() % n);
            if (g == 0) u.push_back("h q[" + std::to_string(a) + "]");
            else if (g == 1) u.push_back("s q[" + std::to_string(a) + "]");
            else if (g == 2 || g == 3) {
                int b = static_cast<int>(rng() % (n - 1));
                if (b >= a) ++b;
                u.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "]");
            } else {
                u.push_back((rng() & 1) ? ("t q[" + std::to_string(a) + "]")
                                        : ("tdg q[" + std::to_string(a) + "]"));
            }
        }
        std::vector<std::string> body;
        body.push_back("h q[0]");
        body.insert(body.end(), u.begin(), u.end());
        const int qb = 1 + static_cast<int>(rng() % (n - 1));
        body.push_back("h q[" + std::to_string(qb) + "]");
        body.push_back("s q[" + std::to_string(qb) + "]");
        body.push_back("s q[" + std::to_string(qb) + "]");
        body.push_back("h q[" + std::to_string(qb) + "]");
        for (auto it = u.rbegin(); it != u.rend(); ++it) body.push_back(inv_gate(*it));
        const std::vector<int> meas = {0};
        const bool chk = (n <= 5);
        if (test_circuit("otoc_" + std::to_string(i), n, body, meas, s_otoc, chk, {2, 3, 4}, {0, 3})) return 1;
    }

    auto print_cs = [](const char* name, const ClassStats& c) {
        std::printf("  %-14s total=%2d runs=%3d raw_better=%2d raw_worse_m=%d raw_worse_c=%d guarded_worse=%d max_tvd=%.2e\n",
                    name, c.total, c.checked_runs, c.raw_better_magic,
                    c.raw_worse_magic, c.raw_worse_cut, c.guarded_worse, c.max_tvd);
    };
    print_cs("Clifford+T", s_ct);
    print_cs("Mixed(CS/CCZ)", s_mix);
    print_cs("RUS rz(theta)", s_rz);
    print_cs("OTOC U*X*Ud", s_otoc);

    // Targeted regression checks for Q2 (rz merge + pi/4 snap), Q3 (commuting CS/CCZ merge),
    // and R1b (sole magic gate deleted by sweep 1 -> ran == 1 and msi_circuit succeeds).
    {
        const std::string tdir = "build/tmp_iter_q2q3_test/";
        auto chk_case = [&](const std::string& name, int n, const std::vector<std::string>& body,
                            const std::vector<int>& meas, int expect_rot, int expect_magic) -> bool {
            const VerifyResult v = parse_qasm_str(tdir, name, build_qasm(n, body, meas));
            const Law exact = lines_law(v.circuit_list, n);
            std::vector<std::string> lines = v.circuit_list;
            const int saved = iter_free_merge_mode();
            iter_free_merge_mode() = 1;
            const GroupPassStats st = free_group_pass(lines, v.q_count, 4, 3);
            iter_free_merge_mode() = saved;
            if (!st.ran || st.rot_out != expect_rot || st.magic_out != expect_magic) {
                std::cerr << "FAIL targeted " << name << ": ran=" << st.ran
                          << " rot=" << st.rot_out << " (exp " << expect_rot << ")"
                          << " magic=" << st.magic_out << " (exp " << expect_magic << ")\n";
                return false;
            }
            const double err = tvd(exact, lines_law(lines, n));
            if (err > 1e-11) {
                std::cerr << "FAIL targeted TVD " << name << ": " << err << "\n";
                return false;
            }
            QuCirc qc(tdir, name);
            qc.set_group_mode(4);
            qc.set_complete_readouts(3);
            (void)qc.msi_circuit("", "", false);
            return true;
        };
        if (!chk_case("q2_snap_t", 2, {"h q[0]", "rz(0.39269908169872414) q[0]", "rz(0.39269908169872414) q[0]", "h q[0]"}, {0, 1}, 0, 1)) return 1;
        if (!chk_case("q2_cancel", 2, {"h q[0]", "rz(0.35) q[0]", "h q[1]", "rz(-0.35) q[0]", "h q[0]"}, {0, 1}, 0, 0)) return 1;
        if (!chk_case("q3_ccz_ccz", 3, {"h q[0]", "h q[1]", "h q[2]", "ccz q[0],q[1],q[2]", "ccz q[0],q[1],q[2]", "h q[0]", "h q[1]", "h q[2]"}, {0, 1, 2}, 0, 0)) return 1;
        if (!chk_case("q3_cs_cs", 2, {"h q[0]", "h q[1]", "cs q[0],q[1]", "cs q[0],q[1]", "h q[0]", "h q[1]"}, {0, 1}, 0, 0)) return 1;
        if (!chk_case("q3_cs_csdg", 2, {"h q[0]", "h q[1]", "cs q[0],q[1]", "csdg q[0],q[1]", "h q[0]", "h q[1]"}, {0, 1}, 0, 0)) return 1;
        // Same-span CCZ/CS cancellation under GL(k, F_2) in-block CX mixing & Pauli sign flips.
        if (!chk_case("q3_ccz_span_cx", 3,
                      {"h q[0]", "h q[1]", "h q[2]", "ccz q[0],q[1],q[2]",
                       "cx q[0],q[1]", "cx q[1],q[2]", "ccz q[0],q[1],q[2]",
                       "h q[0]", "h q[1]", "h q[2]"},
                      {0, 1, 2}, 0, 0)) return 1;
        if (!chk_case("q3_ccz_span_signed", 4,
                      {"h q[0]", "h q[1]", "h q[2]", "h q[3]", "s q[0]", "cx q[0],q[3]", "h q[1]",
                       "ccz q[0],q[1],q[2]",
                       "cx q[0],q[1]", "cx q[2],q[0]", "h q[1]", "s q[1]", "s q[1]", "h q[1]",
                       "ccz q[0],q[1],q[2]",
                       "cx q[3],q[2]", "h q[0]", "h q[1]", "h q[2]", "h q[3]"},
                      {0, 1, 2, 3}, 0, 0)) return 1;
        if (!chk_case("q3_ccz_span_triple", 3,
                      {"h q[0]", "h q[1]", "h q[2]",
                       "ccz q[0],q[1],q[2]", "cx q[0],q[1]", "ccz q[0],q[1],q[2]",
                       "cx q[1],q[2]", "ccz q[0],q[1],q[2]",
                       "h q[0]", "h q[1]", "h q[2]"},
                      {0, 1, 2}, 0, 3)) return 1;
        if (!chk_case("q3_ccz_span_blocked", 3,
                      {"h q[0]", "h q[1]", "h q[2]",
                       "ccz q[0],q[1],q[2]", "h q[0]", "t q[0]", "h q[0]",
                       "cx q[0],q[1]", "ccz q[0],q[1],q[2]",
                       "h q[0]", "h q[1]", "h q[2]"},
                      {0, 1, 2}, 0, 7)) return 1;
        if (!chk_case("q3_cs_span_cx", 3,
                      {"h q[0]", "h q[1]", "h q[2]", "s q[0]", "cx q[2],q[1]",
                       "cs q[0],q[1]", "cx q[0],q[1]", "cs q[0],q[1]",
                       "h q[0]", "h q[1]", "h q[2]"},
                      {0, 1, 2}, 0, 0)) return 1;
        if (!chk_case("q3_cs_csdg_span_signed", 3,
                      {"h q[0]", "h q[1]", "h q[2]", "cx q[0],q[2]",
                       "cs q[0],q[1]", "cx q[1],q[0]", "h q[0]", "s q[0]", "s q[0]", "h q[0]",
                       "csdg q[0],q[1]",
                       "h q[0]", "h q[1]", "h q[2]"},
                      {0, 1, 2}, 0, 0)) return 1;
        // 25 randomized planted same-span CCZ and CS/CSdg pairs in arbitrary Clifford frames.
        for (int idx = 0; idx < 25; ++idx) {
            const int n = 4;
            const bool is_ccz = (idx < 15);
            const int k = is_ccz ? 3 : 2;
            std::vector<std::string> body;
            for (int q = 0; q < n; ++q) body.push_back("h q[" + std::to_string(q) + "]");
            // Random prefix Clifford
            for (int s = 0; s < 10; ++s) {
                int g = static_cast<int>(rng() % 3);
                int a = static_cast<int>(rng() % n);
                if (g == 0) body.push_back("h q[" + std::to_string(a) + "]");
                else if (g == 1) body.push_back("s q[" + std::to_string(a) + "]");
                else {
                    int b = static_cast<int>(rng() % (n - 1));
                    if (b >= a) ++b;
                    body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "]");
                }
            }
            if (is_ccz) body.push_back("ccz q[0],q[1],q[2]");
            else body.push_back(((rng() & 1) ? "cs" : "csdg") + std::string(" q[0],q[1]"));
            // Random in-span GL(k, F_2) CX mixing + Z-basis bit flips (X = H S S H) + diagonal S
            for (int s = 0; s < 6; ++s) {
                int op = static_cast<int>(rng() % 3);
                int a = static_cast<int>(rng() % k);
                if (op == 0) {
                    int b = static_cast<int>(rng() % (k - 1));
                    if (b >= a) ++b;
                    body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "]");
                } else if (op == 1) {
                    body.push_back("h q[" + std::to_string(a) + "]");
                    body.push_back("s q[" + std::to_string(a) + "]");
                    body.push_back("s q[" + std::to_string(a) + "]");
                    body.push_back("h q[" + std::to_string(a) + "]");
                } else {
                    body.push_back("s q[" + std::to_string(a) + "]");
                }
            }
            if (is_ccz) body.push_back("ccz q[0],q[1],q[2]");
            else body.push_back(((rng() & 1) ? "cs" : "csdg") + std::string(" q[0],q[1]"));
            // Random suffix Clifford
            for (int s = 0; s < 8; ++s) {
                int g = static_cast<int>(rng() % 3);
                int a = static_cast<int>(rng() % n);
                if (g == 0) body.push_back("h q[" + std::to_string(a) + "]");
                else if (g == 1) body.push_back("s q[" + std::to_string(a) + "]");
                else {
                    int b = static_cast<int>(rng() % (n - 1));
                    if (b >= a) ++b;
                    body.push_back("cx q[" + std::to_string(a) + "],q[" + std::to_string(b) + "]");
                }
            }
            if (!chk_case("q3_span_rand_" + std::to_string(idx), n, body, {0, 1, 2, 3}, 0, 0)) return 1;
        }
        if (!chk_case("r1b_sole_t", 3, {"h q[0]", "h q[1]", "t q[2]", "h q[0]"}, {0, 1}, 0, 0)) return 1;
        std::filesystem::remove_all(tdir);
    }

    const int total_bad = s_ct.guarded_worse + s_mix.guarded_worse + s_rz.guarded_worse + s_otoc.guarded_worse;
    if (total_bad > 0) return 1;
    std::printf("ALL ITER_FREE_MERGE TESTS PASSED (0 guarded regressions, TVD < 1e-11).\n");
    return 0;
}
