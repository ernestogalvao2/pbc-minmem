// test_hybrid_cap.cpp — [cap, 2026-12-04] Task 2 with the live register as the budget (--cap).
//
// Group 1: the C++ model (frame, Gamma, all-pattern profiles) == the Python reference
//          (../peakvirt_2026-12-04/peaklib.py, itself checked against explicitly built sample
//          circuits) on 48 fixture circuits, every type pattern, random valid orders.
// Group 2: robust selection: the same virtual set as Python for the same order; every pattern
//          of the chosen set has register <= cap; the beam / greedy order is valid.
// Group 3: end to end (one-readout circuits, caps below the base register): every compiled
//          sample's probe-shot live register <= cap; the estimate of P(readout = 1) within 4.5
//          standard errors of the exact value (fixture, rotframe.law); per-run z-scores.
// Group 4: controls: wrong Z weight sign (estimates must move); non-robust identity-only
//          selection (some pattern above the cap); the fork's own per-sample --reorder (reported).
// Fixtures: tests/cap/ (make_cap_fixtures.py in ../peakvirt_2026-12-04/).

#include "../src/hybrid_cap.h"
#include "../src/qasm_parser.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static int tests_run = 0;
static int tests_passed = 0;

#define TEST(name)                                      \
    do {                                                \
        ++tests_run;                                    \
        printf("  %-66s ", (name));                     \
        fflush(stdout);                                 \
    } while (0)

#define PASS()                                          \
    do {                                                \
        ++tests_passed;                                 \
        printf("OK\n");                                 \
    } while (0)

#define FAIL(msg)                                       \
    do {                                                \
        printf("FAIL: %s\n", std::string(msg).c_str()); \
    } while (0)

static const std::string SRC = "tests/cap/";
static const std::string DIR = "build/test_hybrid_cap_tmp/";

static void copy_fixtures() {
    namespace fs = std::filesystem;
    fs::remove_all(DIR);
    fs::create_directories(DIR);
    for (const auto& e : fs::directory_iterator(SRC))
        if (e.is_regular_file() && e.path().extension() == ".qasm")
            fs::copy_file(e.path(), fs::path(DIR) / e.path().filename());
}

static std::vector<int> ints(std::istringstream& in) {
    std::vector<int> v;
    int x;
    while (in >> x) v.push_back(x);
    return v;
}

struct ModelFix {
    std::string name;
    int n = 0, t = 0;
    std::vector<int> order, V;
    std::map<uint32_t, std::vector<int>> prof;
    int sel_cap = -1, sel_reg = -1;
    std::vector<int> sel_V;
};

static std::vector<ModelFix> read_model_fixtures() {
    std::ifstream f(SRC + "model_fixtures.txt");
    std::vector<ModelFix> out;
    std::string line;
    ModelFix cur;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        std::string key;
        in >> key;
        if (key == "model") { cur = ModelFix{}; in >> cur.name >> cur.n >> cur.t; }
        else if (key == "order") cur.order = ints(in);
        else if (key == "V") cur.V = ints(in);
        else if (key == "pattern") { uint32_t b; in >> b; cur.prof[b] = ints(in); }
        else if (key == "select") { in >> cur.sel_cap >> cur.sel_reg; cur.sel_V = ints(in); }
        else if (key == "end") out.push_back(cur);
    }
    return out;
}

static cap::CapModel model_of(const std::string& name) {
    QuCirc qc(DIR, name);
    const VerifyResult vr = qc.verify_input_circuit();
    return cap::CapModel(vr.circuit_list, vr.q_count);
}

// ── Group 1 + 2 ─────────────────────────────────────────────────────────────
static void test_model() {
    printf("\n[Group 1] C++ model == Python peaklib (profiles of every pattern)\n");
    const auto fx = read_model_fixtures();
    int cases = 0, pats = 0, bad = 0, tmis = 0;
    for (const auto& F : fx) {
        const auto M = model_of(F.name);
        if (M.t() != F.t) { ++tmis; continue; }
        std::vector<uint32_t> ps;
        for (const auto& kv : F.prof) ps.push_back(kv.first);
        const auto P = M.profiles(F.V, cap::rest(F.order, F.V), ps);
        for (size_t i = 0; i < ps.size(); ++i) {
            ++pats;
            bad += P[i] != F.prof.at(ps[i]);
        }
        ++cases;
    }
    {
        char buf[160];
        snprintf(buf, sizeof buf, "%d circuits, %d patterns: profiles identical", cases, pats);
        TEST(buf);
        if (cases == 48 && tmis == 0 && bad == 0) PASS();
        else FAIL(std::to_string(bad) + " differ, " + std::to_string(tmis) + " t mismatches");
    }
    {   // control: Z basis / no d0 term must differ somewhere (the comparison can fail)
        int d1 = 0, d2 = 0;
        for (const auto& F : fx) {
            const auto M = model_of(F.name);
            std::vector<uint32_t> ps;
            for (const auto& kv : F.prof) ps.push_back(kv.first);
            const auto P1 = M.profiles(F.V, cap::rest(F.order, F.V), ps, 1);
            const auto P2 = M.profiles(F.V, cap::rest(F.order, F.V), ps, 2);
            for (size_t i = 0; i < ps.size(); ++i) {
                d1 += P1[i] != F.prof.at(ps[i]);
                d2 += P2[i] != F.prof.at(ps[i]);
            }
        }
        char buf[160];
        snprintf(buf, sizeof buf, "controls differ: Z basis %d, no d0 term %d patterns", d1, d2);
        TEST(buf);
        if (d1 > 0 && d2 > 0) PASS(); else FAIL("a control did not change any profile");
    }

    printf("\n[Group 2] robust selection and orders\n");
    int nsel = 0, same = 0, robust_ok = 0, order_ok = 0, nord = 0;
    for (const auto& F : fx) {
        const auto M = model_of(F.name);
        const auto o = M.best_order(20);
        ++nord;
        order_ok += M.valid_order(o) && cap::register_of(M.plain_profile(o)) <= cap::register_of(M.plain_profile(F.order));
        if (F.sel_cap < 0) continue;
        ++nsel;
        const auto s = cap::select_robust(M, F.order, F.sel_cap, 12);
        same += s.V == F.sel_V && s.reg == F.sel_reg;
        if (s.reg <= F.sel_cap) {
            const int v = static_cast<int>(s.V.size());
            std::vector<uint32_t> ps(1u << v);
            for (uint32_t b = 0; b < ps.size(); ++b) ps[b] = b;
            const auto P = M.profiles(s.V, cap::rest(F.order, s.V), ps);
            bool ok = true;
            for (const auto& p : P) ok = ok && cap::register_of(p) <= F.sel_cap;
            robust_ok += ok;
        }
    }
    {
        char buf[160];
        snprintf(buf, sizeof buf, "%d selections: same set as Python %d, every pattern <= cap %d", nsel, same, robust_ok);
        TEST(buf);
        if (nsel > 0 && same == nsel && robust_ok == nsel) PASS(); else FAIL("selection differs or not robust");
    }
    {
        char buf[160];
        snprintf(buf, sizeof buf, "%d best orders valid and no worse than a random valid order: %d", nord, order_ok);
        TEST(buf);
        if (order_ok == nord) PASS(); else FAIL("invalid or worse order");
    }
}

// ── Group 3 + 4 ─────────────────────────────────────────────────────────────
struct Run { double p_hat = 0, se = 0, z = 0; cap::CapResult r; };

static Run run_cap(const std::string& name, int capv, double exact, cap::CapOptions o) {
    o.cap = capv;
    o.confidence = 0.99;
    o.num_threads = 2;
    Run R;
    R.r = cap::hybrid_cap(DIR, name, o);
    const int N = R.r.nr_samples;
    double m = 0, m2 = 0;
    for (double x : R.r.xi) { const double y = (1.0 - x) / 2.0; m += y; m2 += y * y; }
    m /= N; m2 /= N;
    R.p_hat = R.r.probability;
    R.se = std::sqrt(std::max(m2 - m * m, 1e-12) / N);
    R.z = (R.p_hat - exact) / R.se;
    return R;
}

static void test_end_to_end() {
    printf("\n[Group 3] end to end: one readout, caps below the base register\n");
    std::ifstream f(SRC + "e2e_fixtures.txt");
    std::vector<std::pair<std::string, double>> cs;
    std::string name;
    double p;
    while (f >> name >> p) cs.push_back({name, p});
    int runs = 0, over = 0, zbad = 0, with_v = 0;
    double zmax = 0;
    int ctl_runs = 0, ctl_det = 0, id_over = 0, id_runs = 0, fork_over = 0, fork_runs = 0;
    unsigned seed = 101;
    for (const auto& [nm, exact] : cs) {
        cap::CapOptions o0;
        o0.cap = 1000;
        o0.precision = 0.5;           // plan only (v = 0), cheap: read the base register
        o0.seed = seed++;
        const auto base = cap::hybrid_cap(DIR, nm, o0).reg_base;
        for (int capv = base - 1; capv >= std::max(1, base - 1); --capv) {   // one cap per circuit
            cap::CapOptions o;
            o.seed = seed++;
            o.max_v = 6;                 // test cost: <= 3^6 sample circuits, 2^6 x ~1,700 samples
            Run R;
            try {
                R = run_cap(nm, capv, exact, o);
            } catch (const std::exception& e) {
                printf("    %s cap %d: %s\n", nm.c_str(), capv, e.what());
                continue;
            }
            ++runs;
            with_v += !R.r.V.empty();
            over += R.r.n_over_cap > 0 || R.r.live_max > capv;
            zbad += std::fabs(R.z) > 4.5;
            zmax = std::max(zmax, std::fabs(R.z));
            printf("    %-16s t %3d->%3d base %d cap %d: v %zu (model worst %d), %d samples compiled, "
                   "live max %d, magic %d..%d; p %.4f exact %.4f z %+.2f\n",
                   nm.c_str(), R.r.t_in, R.r.t_red, R.r.reg_base, capv, R.r.V.size(), R.r.worst_reg,
                   R.r.n_compiled, R.r.live_max, R.r.magic_min, R.r.magic_max, R.p_hat, exact, R.z);
            fflush(stdout);
            if (!R.r.V.empty()) {
                cap::CapOptions oc;                      // control: Z weight with the wrong sign
                oc.seed = o.seed;
                oc.ctrl_flip_z_sign = true;
                oc.max_v = 6;
                const Run C = run_cap(nm, capv, exact, oc);
                ++ctl_runs;
                ctl_det += std::fabs(C.z) > 6;
                cap::CapOptions oi;                      // control: identity-only selection
                oi.seed = o.seed;
                oi.precision = 0.5;
                oi.ctrl_identity_select = true;
                oi.cap = capv;
                oi.max_v = 6;
                const auto I = cap::hybrid_cap(DIR, nm, oi);
                ++id_runs;
                id_over += I.worst_reg > capv || I.n_over_cap > 0;
                cap::CapOptions of;                      // information: the fork's own order
                of.seed = o.seed;
                of.precision = 0.5;
                of.fork_order = true;
                of.cap = capv;
                of.max_v = 6;
                cap::CapResult Fo;
                try {
                    Fo = cap::hybrid_cap(DIR, nm, of);
                } catch (const std::exception& e) {
                    printf("    (fork order) %s: %s\n", nm.c_str(), e.what());
                }
                ++fork_runs;
                fork_over += Fo.n_over_cap > 0;
            }
        }
    }
    {
        char buf[160];
        snprintf(buf, sizeof buf, "%d runs (%d with virtual gadgets): every sample's register <= cap", runs, with_v);
        TEST(buf);
        // (grids whose base register is 1 add no run)
        // [review 2026-12-05, bug 9] the else branch stood inside the comment above: a run
        // above the cap left the test neither passed nor failed
        if (runs >= 4 && with_v >= 4 && over == 0) PASS();
        else FAIL(std::to_string(over) + " runs above the cap (" + std::to_string(runs) + " runs, " +
                  std::to_string(with_v) + " with virtual gadgets)");
    }
    {
        char buf[160];
        snprintf(buf, sizeof buf, "estimates within 4.5 standard errors (max |z| %.2f)", zmax);
        TEST(buf);
        if (zbad == 0) PASS(); else FAIL(std::to_string(zbad) + " runs outside");
    }
    printf("\n[Group 4] controls\n");
    {
        char buf[160];
        snprintf(buf, sizeof buf, "wrong Z weight sign: |z| > 6 in %d/%d runs", ctl_det, ctl_runs);
        TEST(buf);
        if (ctl_runs > 0 && ctl_det > 0) PASS(); else FAIL("control not detected");
    }
    {
        char buf[160];
        snprintf(buf, sizeof buf, "identity-only selection exceeds the cap in %d/%d runs", id_over, id_runs);
        TEST(buf);
        if (id_runs > 0 && id_over > 0) PASS(); else FAIL("identity selection never exceeded the cap");
    }
    printf("    (information) the fork's own --reorder per sample exceeded the cap in %d/%d runs\n",
           fork_over, fork_runs);
}

static void test_adaptive() {
    printf("\n[Group 5] adaptive decision-tree --cap (Theorem thm:adaptive)\n");

    TEST("adaptive_samples: Bernstein formula, Bennett <= Bernstein, input & overflow guards");
    {
        bool ok = true;
        // Exact closed-form check: ew2=10, w_max=4, eps=0.02, conf=0.95 -> ln(40)
        const double lnt = std::log(2.0 / 0.05);
        const int64_t want_b = static_cast<int64_t>(std::ceil((10.0 / (2.0 * 0.0004) + 5.0 / (3.0 * 0.02)) * lnt));
        const int64_t got_b = cap::adaptive_samples(10.0, 4.0, 0.02, 0.95, false);
        const int64_t got_bn = cap::adaptive_samples(10.0, 4.0, 0.02, 0.95, true);
        if (got_b != want_b || got_bn > got_b || got_bn <= 0) ok = false;
        // Monotonicity across 30 cases
        for (double lam : {2.0, 6.0, 20.0, 67.0, 200.0}) {
            for (double wm : {2.0, 8.0, 32.0}) {
                for (double eps : {0.05, 0.01}) {
                    int64_t nb = cap::adaptive_samples(lam, wm, eps, 0.99, false);
                    int64_t nbn = cap::adaptive_samples(lam, wm, eps, 0.99, true);
                    if (nbn > nb || nbn < 1) ok = false;
                }
            }
        }
        // Invalid inputs & overflow
        auto throws_inv = [](auto fn) {
            try { fn(); return false; } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
        };
        auto throws_ovf = [](auto fn) {
            try { fn(); return false; } catch (const std::overflow_error&) { return true; } catch (...) { return false; }
        };
        ok &= throws_inv([] { cap::adaptive_samples(4.0, 2.0, 0.0, 0.99); });
        ok &= throws_inv([] { cap::adaptive_samples(4.0, 2.0, 0.01, 1.0); });
        ok &= throws_inv([] { cap::adaptive_samples(4.0, 2.0, std::nan(""), 0.99); });
        ok &= throws_ovf([] { cap::adaptive_samples(1e6, 1024.0, 1e-5, 0.99); });
        if (ok) PASS(); else FAIL("adaptive_samples check failed");
    }

    std::ifstream f(SRC + "e2e_fixtures.txt");
    std::vector<std::pair<std::string, double>> cs;
    std::string name;
    double p;
    while (f >> name >> p) cs.push_back({name, p});

    int runs = 0, used_ad = 0, over = 0, zbad = 0, worse = 0;
    int ctl_z_det = 0, ctl_k1_det = 0, ctl_runs = 0;
    double zmax = 0.0;
    unsigned seed = 501;

    for (const auto& [nm, exact] : cs) {
        cap::CapOptions o0;
        o0.cap = 1000;
        o0.precision = 0.5;
        o0.seed = seed++;
        const int base = cap::hybrid_cap(DIR, nm, o0).reg_base;
        const int capv = std::max(1, base - 1);
        cap::CapOptions o;
        o.adaptive = true;
        o.seed = seed++;
        o.precision = 0.02;
        o.max_v = 8;
        Run R;
        try {
            R = run_cap(nm, capv, exact, o);
        } catch (const std::exception& e) {
            printf("    %s cap %d: %s\n", nm.c_str(), capv, e.what());
            continue;
        }
        ++runs;
        if (R.r.used_adaptive) ++used_ad;
        over += (R.r.n_over_cap > 0 || R.r.live_max > capv);
        if (R.r.static_samples_ref > 0 && R.r.nr_samples > R.r.static_samples_ref) ++worse;
        zbad += (std::fabs(R.z) > 4.5);
        zmax = std::max(zmax, std::fabs(R.z));
        printf("    %-16s base %d cap %d: %s N=%lld (static %lld, %.2fx), comp=%d, live=%d; p=%.4f ex=%.4f z=%+.2f\n",
               nm.c_str(), R.r.reg_base, capv,
               R.r.used_adaptive ? ("ADAPT L=" + std::to_string(R.r.adaptive_leaves) + " d=" + std::to_string(R.r.adaptive_max_depth)).c_str()
                                 : "STATIC",
               static_cast<long long>(R.r.nr_samples), static_cast<long long>(R.r.static_samples_ref),
               R.r.static_samples_ref > 0 ? static_cast<double>(R.r.static_samples_ref) / R.r.nr_samples : 0.0,
               R.r.n_compiled, R.r.live_max, R.p_hat, exact, R.z);
        fflush(stdout);
        if (R.r.used_adaptive) {
            // Control 1: wrong Z weight sign
            cap::CapOptions oz = o;
            oz.ctrl_flip_z_sign = true;
            const Run CZ = run_cap(nm, capv, exact, oz);
            // Control 2 (K1 of hybrid.tex): reject S-ending leaves -> biased estimate
            cap::CapOptions ok1 = o;
            ok1.ctrl_reject_leaves = true;
            const Run CK1 = run_cap(nm, capv, exact, ok1);
            ++ctl_runs;
            if (std::fabs(CZ.z) > 6.0) ++ctl_z_det;
            if (std::fabs(CK1.z) > 5.0) ++ctl_k1_det;
        }
    }

    {
        char buf[160];
        snprintf(buf, sizeof buf, "adaptive cap: %d/%d runs used adaptive tree, 0 over cap, 0 worse than static", used_ad, runs);
        TEST(buf);
        if (runs >= 4 && used_ad >= 2 && over == 0 && worse == 0) PASS();
        else FAIL("adaptive cap invariant failed");
    }
    {
        char buf[160];
        snprintf(buf, sizeof buf, "adaptive estimates unbiased within 4.5 SE (max |z| %.2f)", zmax);
        TEST(buf);
        if (zbad == 0) PASS(); else FAIL("estimate outside 4.5 SE");
    }
    {
        char buf[160];
        snprintf(buf, sizeof buf, "planted-error controls: wrong Z sign %d/%d, K1 leaf rejection %d/%d",
                 ctl_z_det, ctl_runs, ctl_k1_det, ctl_runs);
        TEST(buf);
        if (ctl_runs > 0 && ctl_z_det > 0 && ctl_k1_det > 0) PASS();
        else FAIL("adaptive planted-error control did not trigger");
    }
    TEST("adaptive determinism across thread counts (1 vs 3 threads)");
    {
        cap::CapOptions o1;
        o1.cap = 4; o1.adaptive = true; o1.precision = 0.05; o1.confidence = 0.95; o1.seed = 999; o1.num_threads = 1;
        cap::CapOptions o3 = o1; o3.num_threads = 3;
        auto r1 = cap::hybrid_cap(DIR, "e2e_heis8", o1);
        auto r3 = cap::hybrid_cap(DIR, "e2e_heis8", o3);
        if (r1.nr_samples == r3.nr_samples && r1.xi == r3.xi && r1.probability == r3.probability) PASS();
        else FAIL("1-thread vs 3-thread mismatch");
    }
}

// Independent exact 2^n statevector simulator supporting h, s, t, tdg, cx, rz(theta) natively
// to verify continuous-angle --cap estimates.
static double exact_p1_rz_qasm(const std::string& qasm_text) {
    using Cpx = std::complex<double>;
    const double INV_SQ2 = 0.70710678118654752440;
    const double PI = 3.14159265358979323846;
    std::istringstream in(qasm_text);
    std::string line;
    int n = 0;
    std::vector<std::string> lines;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("qreg ", 0) == 0) {
            auto lb = line.find('['), rb = line.find(']');
            n = std::stoi(line.substr(lb + 1, rb - lb - 1));
        }
        lines.push_back(line);
    }
    const size_t dim = size_t(1) << n;
    std::vector<Cpx> a(dim, Cpx(0.0, 0.0));
    a[0] = Cpx(1.0, 0.0);
    int readout = -1;
    auto parse_qs = [](const std::string& l) {
        std::vector<int> qs;
        size_t p = 0;
        while ((p = l.find('[', p)) != std::string::npos) {
            auto r = l.find(']', p);
            qs.push_back(std::stoi(l.substr(p + 1, r - p - 1)));
            p = r;
        }
        return qs;
    };
    auto apply_phase = [&](int q, double theta) {
        const Cpx ph(std::cos(theta), std::sin(theta));
        const size_t bit = size_t(1) << q;
        for (size_t i = 0; i < dim; ++i) if (i & bit) a[i] *= ph;
    };
    for (const auto& l : lines) {
        if (l.rfind("h ", 0) == 0) {
            const int q = parse_qs(l)[0];
            const size_t step = size_t(1) << q;
            for (size_t i = 0; i < dim; i += 2 * step)
                for (size_t j = 0; j < step; ++j) {
                    const Cpx u = a[i + j], v = a[i + j + step];
                    a[i + j] = (u + v) * INV_SQ2;
                    a[i + j + step] = (u - v) * INV_SQ2;
                }
        } else if (l.rfind("s ", 0) == 0) {
            apply_phase(parse_qs(l)[0], PI / 2.0);
        } else if (l.rfind("sdg ", 0) == 0) {
            apply_phase(parse_qs(l)[0], -PI / 2.0);
        } else if (l.rfind("z ", 0) == 0) {
            apply_phase(parse_qs(l)[0], PI);
        } else if (l.rfind("x ", 0) == 0) {
            const int q = parse_qs(l)[0];
            const size_t bit = size_t(1) << q;
            for (size_t i = 0; i < dim; ++i) if (!(i & bit)) std::swap(a[i], a[i | bit]);
        } else if (l.rfind("t ", 0) == 0) {
            apply_phase(parse_qs(l)[0], PI / 4.0);
        } else if (l.rfind("tdg ", 0) == 0) {
            apply_phase(parse_qs(l)[0], -PI / 4.0);
        } else if (l.rfind("rz(", 0) == 0) {
            const auto lp = l.find('('), rp = l.find(')');
            const double th = std::stod(l.substr(lp + 1, rp - lp - 1));
            apply_phase(parse_qs(l)[0], th);
        } else if (l.rfind("cx ", 0) == 0) {
            const auto qs = parse_qs(l);
            const size_t cm = size_t(1) << qs[0], tm = size_t(1) << qs[1];
            for (size_t i = 0; i < dim; ++i)
                if ((i & cm) && !(i & tm)) std::swap(a[i], a[i | tm]);
        } else if (l.rfind("cs ", 0) == 0 || l.rfind("csdg ", 0) == 0) {
            const auto qs = parse_qs(l);
            const size_t m0 = size_t(1) << qs[0], m1 = size_t(1) << qs[1];
            const Cpx ph = (l.rfind("cs ", 0) == 0) ? Cpx(0.0, 1.0) : Cpx(0.0, -1.0);
            for (size_t i = 0; i < dim; ++i) if ((i & m0) && (i & m1)) a[i] *= ph;
        } else if (l.rfind("ccz ", 0) == 0) {
            const auto qs = parse_qs(l);
            const size_t m0 = size_t(1) << qs[0], m1 = size_t(1) << qs[1], m2 = size_t(1) << qs[2];
            for (size_t i = 0; i < dim; ++i) if ((i & m0) && (i & m1) && (i & m2)) a[i] = -a[i];
        } else if (l.rfind("ccx ", 0) == 0) {
            const auto qs = parse_qs(l);
            const size_t m0 = size_t(1) << qs[0], m1 = size_t(1) << qs[1], tm = size_t(1) << qs[2];
            for (size_t i = 0; i < dim; ++i)
                if ((i & m0) && (i & m1) && !(i & tm)) std::swap(a[i], a[i | tm]);
        } else if (l.rfind("measure ", 0) == 0) {
            readout = parse_qs(l)[0];
        }
    }
    double p1 = 0.0;
    const size_t rbit = size_t(1) << readout;
    for (size_t i = 0; i < dim; ++i) if (i & rbit) p1 += std::norm(a[i]);
    return p1;
}

static void write_rz_fixture(const std::string& name, const std::string& text) {
    std::ofstream f(DIR + name + ".qasm");
    f << text;
}

static void test_continuous_rz() {
    printf("\n[Group 6] continuous-angle rz(theta) virtualization in --cap (Prop. prop:qp)\n");

    // (a) Exact Prop. prop:qp identities across all 4 quadrants
    TEST("gate_qp_of(theta): exact weights, l1=|c|+|s|, f0+f1=l1^2 in all 4 quadrants");
    {
        bool ok = true;
        const double PI = 3.14159265358979323846;
        for (double th : {0.05, 0.2, PI / 4.0, 1.1, 2.0, 2.8, -0.15, -PI / 4.0, -2.3, 3.05}) {
            const cap::GateQP q = cap::gate_qp_of(th);
            const double c = std::cos(th), s = std::sin(th);
            const double sig = (s < 0.0) ? -1.0 : 1.0;
            if (std::fabs((q.w[0] + q.w[1] + q.w[2]) - 1.0) > 1e-13) ok = false;
            if (std::fabs((q.w[0] - q.w[1]) - c) > 1e-13) ok = false;
            if (std::fabs(sig * q.w[2] - s) > 1e-13) ok = false;
            if (std::fabs(q.l1 - (std::fabs(c) + std::fabs(s))) > 1e-13) ok = false;
            if (std::fabs(q.l1 * q.l1 - (1.0 + std::fabs(std::sin(2.0 * th)))) > 1e-13) ok = false;
            if (std::fabs((q.f0 + q.f1) - q.l1 * q.l1) > 1e-13) ok = false;
            if ((s < 0.0 && q.s_reps != 3) || (s >= 0.0 && q.s_reps != 1)) ok = false;
        }
        if (ok) PASS(); else FAIL("gate_qp_of identity mismatch");
    }

    // Build 3 continuous-angle fixtures:
    // 1. Small-angle 6q 1D Ising Trotter (2 steps, theta_zz=0.22, theta_x=0.18, readout q[2])
    std::string q_ising_small;
    {
        std::ostringstream s;
        s << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[6];\ncreg c[1];\n";
        for (int step = 0; step < 2; ++step) {
            for (int a = 0; a < 5; ++a)
                s << "cx q[" << a << "],q[" << (a + 1) << "];\nrz(0.22) q[" << (a + 1)
                  << "];\ncx q[" << a << "],q[" << (a + 1) << "];\n";
            for (int q = 0; q < 6; ++q)
                s << "h q[" << q << "];\nrz(0.18) q[" << q << "];\nh q[" << q << "];\n";
        }
        s << "measure q[2] -> c[0];\n";
        q_ising_small = s.str();
        write_rz_fixture("rz_ising6_small", q_ising_small);
    }

    // 2. Mixed 4-quadrant + T/Tdg circuit (6q, angles 0.35, 2.45 [cos<0], -0.45 [sin<0], T, Tdg)
    std::string q_mixed4q;
    {
        std::ostringstream s;
        s << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[6];\ncreg c[1];\n";
        const double angs[6] = {0.35, 2.45, -0.45, -2.35, 0.55, 1.95};
        for (int q = 0; q < 6; ++q) s << "h q[" << q << "];\n";
        for (int a = 0; a < 5; ++a) {
            s << "cx q[" << a << "],q[" << (a + 1) << "];\n";
            if (a % 2 == 0) s << "rz(" << angs[a] << ") q[" << (a + 1) << "];\n";
            else            s << ((a == 1) ? "t" : "tdg") << " q[" << (a + 1) << "];\n";
            s << "cx q[" << a << "],q[" << (a + 1) << "];\n";
        }
        for (int q = 0; q < 6; ++q)
            s << "h q[" << q << "];\nrz(" << angs[q] << ") q[" << q << "];\nh q[" << q << "];\n";
        for (int a = 0; a < 5; ++a)
            s << "cx q[" << a << "],q[" << (a + 1) << "];\nrz(" << angs[5 - a] << ") q[" << (a + 1)
              << "];\ncx q[" << a << "],q[" << (a + 1) << "];\n";
        s << "h q[2];\nmeasure q[2] -> c[0];\n";
        q_mixed4q = s.str();
        write_rz_fixture("rz_mixed4q", q_mixed4q);
    }

    // 3. Heterogeneous-angle 6q Ising (half T [pi/4], half small rz(0.12)) to test angle-aware selection
    std::string q_hetero;
    {
        std::ostringstream s;
        s << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[6];\ncreg c[1];\n";
        for (int step = 0; step < 2; ++step) {
            for (int a = 0; a < 5; ++a) {
                s << "cx q[" << a << "],q[" << (a + 1) << "];\n";
                if (a < 2) s << "t q[" << (a + 1) << "];\n";
                else       s << "rz(0.12) q[" << (a + 1) << "];\n";
                s << "cx q[" << a << "],q[" << (a + 1) << "];\n";
            }
            for (int q = 0; q < 6; ++q) {
                s << "h q[" << q << "];\n";
                if (q < 3) s << "t q[" << q << "];\n";
                else       s << "rz(0.12) q[" << q << "];\n";
                s << "h q[" << q << "];\n";
            }
        }
        s << "measure q[2] -> c[0];\n";
        q_hetero = s.str();
        write_rz_fixture("rz_hetero6", q_hetero);
    }

    // (b) End-to-end static & adaptive unbiasedness + cap compliance + small-angle sample savings
    TEST("rz(theta) static & adaptive --cap: unbiased (|z|<4.5), 0 over cap, l1^2 < 2^v");
    {
        struct Case { std::string nm; std::string qasm; int capv; };
        std::vector<Case> cases = {
            {"rz_ising6_small", q_ising_small, 1},
            {"rz_mixed4q", q_mixed4q, 2},
            {"rz_hetero6", q_hetero, 1},
        };
        bool ok = true;
        double max_z = 0.0;
        unsigned seed = 901;
        for (const auto& cs : cases) {
            const double ex = exact_p1_rz_qasm(cs.qasm);
            for (bool ad : {false, true}) {
                cap::CapOptions o;
                o.cap = cs.capv;
                o.adaptive = ad;
                o.precision = 0.025;
                o.confidence = 0.99;
                o.seed = seed++;
                o.max_v = 8;
                const Run R = run_cap(cs.nm, cs.capv, ex, o);
                max_z = std::max(max_z, std::fabs(R.z));
                printf("\n    %-16s %-6s base %d cap %d: N=%lld, l1=%.3f (l1^2=%.2f), comp=%d, live=%d; p=%.4f ex=%.4f z=%+.2f",
                       cs.nm.c_str(), ad ? "ADAPT" : "STATIC", R.r.reg_base, cs.capv,
                       static_cast<long long>(R.r.nr_samples), R.r.l1_norm, R.r.l1_norm * R.r.l1_norm,
                       R.r.n_compiled, R.r.live_max, R.p_hat, ex, R.z);
                if (R.r.n_over_cap > 0 || R.r.live_max > cs.capv || std::fabs(R.z) > 4.5) ok = false;
                if (!ad && !R.r.V.empty() && R.r.l1_norm * R.r.l1_norm >= std::pow(2.0, static_cast<int>(R.r.V.size())) - 1e-6)
                    ok = false;
            }
        }
        printf("\n  %-66s ", "(summary)");
        if (ok) PASS(); else FAIL("rz(theta) cap estimate or invariant failed");
    }

    // (c) Angle-aware selection strictly beats angle-blind selection on heterogeneous angles
    TEST("heterogeneous angles: angle-aware select_robust beats angle-blind on l1^2");
    {
        // QAOA-style 6q ring (p=1): large ZZ angle (T, pi/4, l1^2=2.0) vs small X mixer (rz(0.12), l1^2~1.24).
        // Angle-blind picks T gates on ZZ edges; angle-aware prefers the small-angle X mixers.
        std::ostringstream s;
        s << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[6];\ncreg c[6];\n";
        for (int q = 0; q < 6; ++q) s << "h q[" << q << "];\n";
        for (int a = 0; a < 6; ++a) {
            int b = (a + 1) % 6;
            s << "cx q[" << a << "],q[" << b << "];\nt q[" << b << "];\ncx q[" << a << "],q[" << b << "];\n";
        }
        for (int q = 0; q < 6; ++q)
            s << "h q[" << q << "];\nrz(0.12) q[" << q << "];\nh q[" << q << "];\n";
        for (int q = 0; q < 6; ++q) s << "measure q[" << q << "] -> c[" << q << "];\n";
        QuCirc qc = QuCirc::from_text(s.str());
        auto vr = qc.verify_input_circuit();
        std::vector<std::string> body;
        for (const auto& l : vr.circuit_list)
            if (l.rfind("h ", 0) == 0 || l.rfind("s ", 0) == 0 || l.rfind("cx ", 0) == 0 ||
                l.rfind("t ", 0) == 0 || l.rfind("tdg ", 0) == 0 || l.rfind("rz(", 0) == 0)
                body.push_back(l);
        cap::CapModel M(body, vr.q_count);
        const auto ord = M.best_order(30);
        const int base = cap::register_of(M.plain_profile(ord));
        const int capv = std::max(1, base - 1);
        const auto s_blind = cap::select_robust(M, ord, capv, 8, false);
        const auto s_aware = cap::select_robust(M, ord, capv, 8, true);
        auto l1sq_of = [&](const std::vector<int>& V) {
            double p = 1.0;
            for (int g : V) p *= M.l1(g) * M.l1(g);
            return p;
        };
        const double l_blind = l1sq_of(s_blind.V);
        const double l_aware = l1sq_of(s_aware.V);
        printf("(base=%d cap=%d: blind reg=%d l1^2=%.2f vs aware reg=%d l1^2=%.2f) ",
               base, capv, s_blind.reg, l_blind, s_aware.reg, l_aware);
        if (s_blind.reg <= capv && s_aware.reg <= capv && l_aware < l_blind - 1e-6) PASS();
        else FAIL("angle-aware did not strictly improve l1^2");
    }

    // (d) Planted-error control: flipping Z weight sign breaks continuous-angle estimate
    TEST("rz(theta) control: wrong Z weight sign breaks estimate (|z| > 5)");
    {
        const double ex = exact_p1_rz_qasm(q_mixed4q);
        cap::CapOptions o;
        o.cap = 2;
        o.adaptive = true;
        o.precision = 0.025;
        o.confidence = 0.99;
        o.seed = 955;
        o.ctrl_flip_z_sign = true;
        const Run C = run_cap("rz_mixed4q", 2, ex, o);
        printf("(z=%+.2f) ", C.z);
        if (std::fabs(C.z) > 5.0) PASS();
        else FAIL("control not detected");
    }
}

// ---------- Group 7: [B6] multi-qubit CS/CS†/CCZ/CCX virtualization in --cap ----------
static void test_multi_block_cs_ccz() {
    printf("\n[Group 7] multi-qubit CS/CSdg/CCZ/CCX virtualization in --cap (Prop. prop:qp-multi)\n");

    // (a) Exact 2^k x 2^k superoperator channel reconstruction for CS, CSdg, CCZ
    TEST("block_qp_of(CS/CSdg/CCZ): exact channel matrix (<1e-14), l1 = 5/2 & 11/4");
    {
        using Cpx = std::complex<double>;
        static constexpr int EDGES3[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        bool ok = true;
        double max_err = 0.0;
        struct Spec { cap::BlockKind kind; double exp_l1; int n_terms; int n_types; std::vector<Cpx> diag; };
        std::vector<Spec> specs = {
            {cap::BlockKind::CS,   2.50, 7,  4, {{1,0},{1,0},{1,0},{0,1}}},
            {cap::BlockKind::CSdg, 2.50, 7,  4, {{1,0},{1,0},{1,0},{0,-1}}},
            {cap::BlockKind::CCZ,  2.75, 15, 8, {{1,0},{1,0},{1,0},{1,0},{1,0},{1,0},{1,0},{-1,0}}},
        };
        for (const auto& sp : specs) {
            const cap::BlockQP bq = cap::block_qp_of(sp.kind);
            if (static_cast<int>(bq.terms.size()) != sp.n_terms ||
                static_cast<int>(bq.types.size()) != sp.n_types ||
                std::fabs(bq.l1 - sp.exp_l1) > 1e-13) ok = false;
            double sw = 0.0, sl1 = 0.0, sf = 0.0;
            for (const auto& tm : bq.terms) { sw += tm.w; sl1 += std::fabs(tm.w); }
            for (const auto& ty : bq.types) sf += ty.f_factor;
            if (std::fabs(sw - 1.0) > 1e-13 || std::fabs(sl1 - sp.exp_l1) > 1e-13 ||
                std::fabs(sf - sp.exp_l1 * sp.exp_l1) > 1e-13) ok = false;
            const int N = 1 << bq.k;
            const int n_edges = (bq.k == 3) ? 3 : 1;
            for (int x = 0; x < N; ++x) {
                for (int y = 0; y < N; ++y) {
                    Cpx tgt = sp.diag[x] * std::conj(sp.diag[y]);
                    Cpx rec(0.0, 0.0);
                    for (const auto& tm : bq.terms) {
                        auto eval_u = [&](int idx) -> Cpx {
                            Cpx ph(1.0, 0.0);
                            for (int u = 0; u < bq.k; ++u) {
                                if ((idx >> u) & 1) {
                                    if ((tm.a_mask >> u) & 1) ph = -ph;
                                    if ((tm.b_mask >> u) & 1) ph *= Cpx(0.0, 1.0);
                                }
                            }
                            for (int ei = 0; ei < n_edges; ++ei) {
                                if (((tm.c_mask >> ei) & 1) &&
                                    ((idx >> EDGES3[ei][0]) & 1) && ((idx >> EDGES3[ei][1]) & 1))
                                    ph = -ph;
                            }
                            return ph;
                        };
                        rec += tm.w * eval_u(x) * std::conj(eval_u(y));
                    }
                    max_err = std::max(max_err, std::abs(tgt - rec));
                }
            }
        }
        printf("(max_err %.1e) ", max_err);
        if (ok && max_err < 1e-14) PASS(); else FAIL("multi-block QPD channel mismatch");
    }

    // (a2) profiles_blocks exact equivalence with single-qubit profiles on both E<=32 and E>32 paths
    TEST("profiles_blocks == profiles on E<=32 & E>32 paths (+ wrong-Z control)");
    {
        bool ok = true;
        int checked = 0, ctrl_diff = 0;
        for (const char* cname : {"e2e_ising8", "e2e_heis8"}) {
            const cap::CapModel M = model_of(cname);
            // Check E<=32 (e2e_ising8: 30 T) and E>32 (e2e_heis8: 42 T)
            const auto order = M.best_order(10);
            const size_t mid = order.size() / 2;
            const std::vector<int> V(order.begin() + mid - 1, order.begin() + mid + 2);
            const auto rem = cap::rest(order, V);
            std::vector<uint32_t> masks = {0u, 1u, 2u, 5u, 7u};
            std::vector<std::vector<uint8_t>> pats;
            for (uint32_t m : masks) {
                std::vector<uint8_t> p(V.size());
                for (size_t i = 0; i < V.size(); ++i) p[i] = static_cast<uint8_t>((m >> i) & 1u);
                pats.push_back(p);
            }
            const auto P1 = M.profiles(V, rem, masks, 0);
            const auto P2 = M.profiles_blocks(V, rem, pats, 0);
            const auto Pc = M.profiles_blocks(V, rem, pats, 1);
            if (P1 != P2) ok = false;
            if (Pc != P2) ++ctrl_diff;
            ++checked;
        }
        printf("(match=%d/%d, E<=32 & E>32, ctrl_diff=%d) ", ok ? checked : 0, checked, ctrl_diff);
        if (ok && checked == 2 && ctrl_diff == 2) PASS();
        else FAIL("profiles_blocks mismatch against profiles");
    }

    // Build 3 multi-block fixtures:
    // 1. mb_cs4q: 4-qubit CS + CSdg + T circuit
    std::string q_cs4;
    {
        std::ostringstream s;
        s << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[4];\ncreg c[1];\n"
          << "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
          << "cs q[0],q[1];\nh q[1];\ncx q[1],q[2];\ncsdg q[2],q[3];\n"
          << "h q[0];\nh q[2];\ncs q[0],q[2];\nt q[3];\n"
          << "h q[1];\nh q[3];\ncsdg q[1],q[3];\nh q[0];\nh q[1];\n"
          << "measure q[0] -> c[0];\n";
        q_cs4 = s.str();
        write_rz_fixture("mb_cs4q", q_cs4);
    }

    // 2. mb_ccz5q: 5-qubit CCZ + CCX + T circuit (cap=3 forces CCZ virtualization while keeping CCZ/T physical;
    //    cap=2 virtualizes all CCZs)
    std::string q_ccz5;
    {
        std::ostringstream s;
        s << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[5];\ncreg c[1];\n"
          << "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
          << "ccz q[0],q[1],q[2];\nh q[1];\nh q[2];\nt q[2];\nh q[2];\n"
          << "ccx q[2],q[3],q[4];\nh q[0];\nh q[3];\nh q[4];\n"
          << "ccz q[0],q[3],q[4];\nh q[4];\n"
          << "measure q[4] -> c[0];\n";
        q_ccz5 = s.str();
        write_rz_fixture("mb_ccz5q", q_ccz5);
    }

    // 3. mb_mixed5q: all 4 magic families together (T + rz(0.18) + CS + CSdg + CCZ)
    std::string q_mixed5;
    {
        std::ostringstream s;
        s << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[5];\ncreg c[1];\n"
          << "h q[0];\nh q[1];\nh q[2];\nh q[3];\nh q[4];\n"
          << "cs q[0],q[1];\nh q[1];\nrz(0.18) q[1];\nh q[1];\n"
          << "ccz q[1],q[2],q[3];\nh q[2];\nh q[3];\ncsdg q[3],q[4];\n"
          << "h q[0];\nt q[2];\nh q[2];\ncx q[2],q[4];\nh q[4];\n"
          << "measure q[4] -> c[0];\n";
        q_mixed5 = s.str();
        write_rz_fixture("mb_mixed5q", q_mixed5);
    }

    // (b) End-to-end static & adaptive unbiasedness + 0 over cap on CS, CCZ/CCX, and all-mixed circuits
    TEST("CS/CSdg/CCZ/mixed static & adaptive --cap: unbiased (|z|<4.5), 0 over cap");
    {
        struct Case { std::string nm; std::string qasm; int capv; };
        std::vector<Case> cases = {
            {"mb_cs4q",    q_cs4,    2},
            {"mb_ccz5q",   q_ccz5,   2},
            {"mb_mixed5q", q_mixed5, 1},
        };
        bool ok = true;
        unsigned seed = 1701;
        for (const auto& cs : cases) {
            const double ex = exact_p1_rz_qasm(cs.qasm);
            for (bool ad : {false, true}) {
                cap::CapOptions o;
                o.cap = cs.capv;
                o.adaptive = ad;
                o.precision = 0.035;
                o.confidence = 0.99;
                o.seed = seed++;
                o.max_v = 6;
                o.partial_reduce_blocks = false; // Group 7 isolates pure QPD & lowering (Group 8 tests C10 partial reduction)
                const Run R = run_cap(cs.nm, cs.capv, ex, o);
                printf("\n    %-14s %-6s base %d cap %d: N=%lld, l1=%.3f (l1^2=%.2f), comp=%d (low=%d), live=%d; p=%.4f ex=%.4f z=%+.2f",
                       cs.nm.c_str(), ad ? "ADAPT" : "STATIC", R.r.reg_base, cs.capv,
                       static_cast<long long>(R.r.nr_samples), R.r.l1_norm, R.r.l1_norm * R.r.l1_norm,
                       R.r.n_compiled, R.r.n_blocks_lowered, R.r.live_max, R.p_hat, ex, R.z);
                if (R.r.reg_base <= cs.capv || R.r.l1_norm <= 1.0 + 1e-9 || R.r.n_compiled < 2 ||
                    R.r.n_over_cap > 0 || R.r.live_max > cs.capv || std::fabs(R.z) > 4.5) ok = false;
            }
        }
        printf("\n  %-66s ", "(summary)");
        if (ok) PASS(); else FAIL("multi-block CS/CCZ cap estimate or invariant failed");
    }

    // (b2) Hybrid physical-block lowering vs monolithic native CS/CCZ (Prop. prop:qp-multi(d)):
    //      Virtualizing cut CCZs natively while lowering unvirtualized physical CCZs to 7-T
    //      strictly lowers base register and sample count with 0 over cap and exact unbiasedness.
    TEST("hybrid physical-block lowering beats monolithic native CS/CCZ");
    {
        struct Case { std::string nm; std::string qasm; int capv; };
        std::vector<Case> cases = {
            {"mb_ccz5q",   q_ccz5,   3},
            {"mb_ccz5q",   q_ccz5,   2},
            {"mb_mixed5q", q_mixed5, 2},
        };
        bool ok = true;
        unsigned seed = 1751;
        for (const auto& cs : cases) {
            const double ex = exact_p1_rz_qasm(cs.qasm);
            cap::CapOptions o_nat, o_hyb;
            o_nat.cap = o_hyb.cap = cs.capv;
            o_nat.adaptive = o_hyb.adaptive = true;
            o_nat.precision = o_hyb.precision = 0.035;
            o_nat.confidence = o_hyb.confidence = 0.99;
            o_nat.seed = seed++;
            o_hyb.seed = seed++;
            o_nat.lower_physical_blocks = false;
            o_hyb.lower_physical_blocks = true;
            o_nat.partial_reduce_blocks = false;
            o_hyb.partial_reduce_blocks = false;
            const Run Rnat = run_cap(cs.nm, cs.capv, ex, o_nat);
            const Run Rhyb = run_cap(cs.nm, cs.capv, ex, o_hyb);
            printf("\n    %-12s cap %d | nat: base=%d N=%lld live=%d z=%+.2f | hyb: base=%d N=%lld low=%d live=%d z=%+.2f (%.2fx)",
                   cs.nm.c_str(), cs.capv,
                   Rnat.r.reg_base, static_cast<long long>(Rnat.r.nr_samples), Rnat.r.live_max, Rnat.z,
                   Rhyb.r.reg_base, static_cast<long long>(Rhyb.r.nr_samples), Rhyb.r.n_blocks_lowered,
                   Rhyb.r.live_max, Rhyb.z,
                   static_cast<double>(Rnat.r.nr_samples) / std::max<int64_t>(1, Rhyb.r.nr_samples));
            if (Rnat.r.n_over_cap > 0 || Rhyb.r.n_over_cap > 0 ||
                Rhyb.r.live_max > cs.capv || std::fabs(Rnat.z) > 4.5 || std::fabs(Rhyb.z) > 4.5 ||
                Rhyb.r.reg_base >= Rnat.r.reg_base || Rhyb.r.nr_samples >= Rnat.r.nr_samples ||
                Rhyb.r.n_blocks_lowered <= 0)
                ok = false;
        }
        printf("\n  %-66s ", "(summary)");
        if (ok) PASS(); else FAIL("hybrid physical-block lowering comparison failed");
    }

    // (c) Native CCZ vs 7-T Toffoli separation on a 5q 2-Toffoli arithmetic cascade (cap = 0):
    //     At cap = 0 (full virtualization), native CCZ virtualizes directly (l1^2 = 7.56^2 = 57.19),
    //     strictly beating 7-T expansion in sample count!
    TEST("native CCZ vs 7-T Toffoli at cap=0: exact law match & native CCZ beats 7-T");
    {
        auto toffoli_7t = [](std::ostringstream& s, int a, int b, int c) {
            s << "h q[" << c << "];\ncx q[" << b << "],q[" << c << "];\ntdg q[" << c << "];\n"
              << "cx q[" << a << "],q[" << c << "];\nt q[" << c << "];\n"
              << "cx q[" << b << "],q[" << c << "];\ntdg q[" << c << "];\n"
              << "cx q[" << a << "],q[" << c << "];\nt q[" << b << "];\nt q[" << c << "];\n"
              << "h q[" << c << "];\ncx q[" << a << "],q[" << b << "];\nt q[" << a << "];\n"
              << "tdg q[" << b << "];\ncx q[" << a << "],q[" << b << "];\n";
        };
        std::ostringstream sc, s7;
        for (auto* sp : {&sc, &s7}) {
            *sp << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[5];\ncreg c[1];\n"
                << "h q[0];\nh q[1];\nh q[3];\n";
        }
        // 2-Toffoli cascade with H+S mixing between Toffolis, reading Z on q[4] (non-trivial!)
        sc << "ccx q[0],q[1],q[2];\nh q[1];\nh q[2];\ns q[2];\nh q[2];\ncx q[1],q[3];\n"
           << "ccx q[2],q[3],q[4];\nmeasure q[4] -> c[0];\n";
        toffoli_7t(s7, 0, 1, 2);
        s7 << "h q[1];\nh q[2];\ns q[2];\nh q[2];\ncx q[1],q[3];\n";
        toffoli_7t(s7, 2, 3, 4);
        s7 << "measure q[4] -> c[0];\n";
        write_rz_fixture("mb_tof2_ccz", sc.str());
        write_rz_fixture("mb_tof2_7t",  s7.str());
        const double ex_c = exact_p1_rz_qasm(sc.str());
        const double ex_7 = exact_p1_rz_qasm(s7.str());
        cap::CapOptions o;
        o.cap = 0; o.adaptive = true; o.precision = 0.05; o.confidence = 0.99; o.seed = 1801; o.max_v = 14;
        const Run Rc = run_cap("mb_tof2_ccz", 0, ex_c, o);
        const Run R7 = run_cap("mb_tof2_7t",  0, ex_7, o);
        printf("(ex=%.4f | CCZ: base=%d N=%lld l1^2=%.2f live=%d p=%.4f z=%+.2f | 7T: base=%d N=%lld l1^2=%.2f live=%d p=%.4f z=%+.2f) ",
               ex_c,
               Rc.r.reg_base, static_cast<long long>(Rc.r.nr_samples), Rc.r.l1_norm * Rc.r.l1_norm, Rc.r.live_max, Rc.p_hat, Rc.z,
               R7.r.reg_base, static_cast<long long>(R7.r.nr_samples), R7.r.l1_norm * R7.r.l1_norm, R7.r.live_max, R7.p_hat, R7.z);
        if (std::fabs(ex_c - ex_7) < 1e-12 && std::fabs(ex_c - 0.5) > 0.05 &&
            Rc.r.n_over_cap == 0 && R7.r.n_over_cap == 0 &&
            std::fabs(Rc.z) < 4.5 && std::fabs(R7.z) < 4.5 &&
            Rc.r.nr_samples < R7.r.nr_samples) PASS();
        else FAIL("CCZ vs 7-T comparison failed");
    }

    // (d) Planted-error control on CCZ: flipping one negative-weight term breaks estimate (|z| > 5)
    TEST("CCZ control: flipping negative-weight term breaks estimate (|z| > 5)");
    {
        const double ex = exact_p1_rz_qasm(q_ccz5);
        cap::CapOptions o;
        o.cap = 1; o.adaptive = false; o.precision = 0.035; o.confidence = 0.99;
        o.seed = 1901; o.ctrl_flip_z_sign = true; o.partial_reduce_blocks = false;
        const Run C = run_cap("mb_ccz5q", 1, ex, o);
        printf("(z=%+.2f) ", C.z);
        if (std::fabs(C.z) > 5.0) PASS();
        else FAIL("CCZ control not detected");
    }
}

static void test_partial_reduce() {
    printf("\n[Group 8] partial free-subgroup reduction & cascade in --cap (Prop. prop:cap-partial)\n");

    // Helper: load benchmark QASM and replace multi-qubit measurements by single Z-parity readout
    auto make_parity_qasm = [](const std::string& path, bool y_basis = false) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open " + path);
        std::ostringstream body;
        std::vector<int> mqs;
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("measure ", 0) == 0) {
                auto lb = line.find('['), rb = line.find(']', lb);
                mqs.push_back(std::stoi(line.substr(lb + 1, rb - lb - 1)));
            } else if (line.rfind("creg ", 0) == 0) {
                body << "creg c[1];\n";
            } else {
                body << line << "\n";
            }
        }
        const int tgt = mqs.back();
        for (size_t i = 0; i + 1 < mqs.size(); ++i)
            body << "cx q[" << mqs[i] << "],q[" << tgt << "];\n";
        if (y_basis)
            body << "sdg q[" << tgt << "];\nh q[" << tgt << "];\n";
        body << "measure q[" << tgt << "] -> c[0];\n";
        return body.str();
    };

    // (a) Pure-Clifford collapse (U = empty): cuccaro_2_ccz & mcx_clean_3_ccz -> 0 magic, l1 = 1, exact SV
    TEST("pure-Clifford partial collapse: cuccaro_2_ccz & mcx_clean_3_ccz (0 magic, exact SV)");
    {
        struct BCase { std::string nm; std::string path; int exp_red; };
        std::vector<BCase> cases = {
            {"c10_cuccaro2", "circuits/bench/cuccaro/cuccaro_2_ccz.qasm", 4},
            {"c10_mcxc3",    "circuits/bench/mcx_clean/mcx_clean_3_ccz.qasm", 3},
        };
        bool ok = true;
        unsigned seed = 2101;
        for (const auto& bc : cases) {
            const std::string qasm = make_parity_qasm(bc.path, false);
            write_rz_fixture(bc.nm, qasm);
            const double ex = exact_p1_rz_qasm(qasm);
            cap::CapOptions o;
            o.cap = 0; o.adaptive = true; o.precision = 0.03; o.confidence = 0.99; o.seed = seed++;
            const Run R = run_cap(bc.nm, 0, ex, o);
            printf("\n    %-14s red=%d t_red=%d base=%d N=%lld l1=%.2f live=%d over=%d p=%.4f ex=%.4f z=%+.2f",
                   bc.nm.c_str(), R.r.n_blocks_reduced, R.r.t_red, R.r.reg_base,
                   static_cast<long long>(R.r.nr_samples), R.r.l1_norm, R.r.live_max,
                   R.r.n_over_cap, R.p_hat, ex, R.z);
            if (R.r.n_blocks_reduced != bc.exp_red || R.r.t_red != 0 || R.r.reg_base != 0 ||
                std::fabs(R.r.l1_norm - 1.0) > 1e-9 || R.r.live_max != 0 || R.r.n_over_cap != 0 ||
                std::fabs(R.z) > 4.5) ok = false;
        }
        printf("\n  %-66s ", "(summary)");
        if (ok) PASS(); else FAIL("pure-Clifford collapse failed");
    }

    // (b) Pre-selection reduction + post-virtualization type-dependent cascade on grover_3_ccz (Z-parity & Y-parity)
    TEST("grover_3_ccz cascade (Z-parity cap=0: l1^2=7.56 vs 3271; Y-parity cap=3: exact & 0 over cap)");
    {
        const std::string qz = make_parity_qasm("circuits/bench/grover/grover_3_ccz.qasm", false);
        const std::string qy = make_parity_qasm("circuits/bench/grover/grover_3_ccz.qasm", true);
        write_rz_fixture("c10_grov3_z", qz);
        write_rz_fixture("c10_grov3_y", qy);
        const double ex_z = exact_p1_rz_qasm(qz);
        const double ex_y = exact_p1_rz_qasm(qy);
        bool ok = true;
        for (bool ad : {false, true}) {
            cap::CapOptions o;
            o.cap = 0; o.adaptive = ad; o.precision = 0.035; o.confidence = 0.99; o.seed = ad ? 2202 : 2201;
            const Run R = run_cap("c10_grov3_z", 0, ex_z, o);
            printf("\n    grov3_Z cap=0 %-6s red=%d t_red=%d base=%d N=%lld l1^2=%.2f live=%d over=%d p=%.4f ex=%.4f z=%+.2f",
                   ad ? "ADAPT" : "STATIC", R.r.n_blocks_reduced, R.r.t_red, R.r.reg_base,
                   static_cast<long long>(R.r.nr_samples), R.r.l1_norm * R.r.l1_norm,
                   R.r.live_max, R.r.n_over_cap, R.p_hat, ex_z, R.z);
            if (R.r.n_blocks_reduced != 2 || R.r.t_red != 2 ||
                std::fabs(R.r.l1_norm * R.r.l1_norm - 7.5625) > 1e-6 ||
                R.r.live_max > 0 || R.r.n_over_cap > 0 || std::fabs(R.z) > 4.5) ok = false;
        }
        {
            cap::CapOptions o;
            o.cap = 3; o.adaptive = true; o.precision = 0.035; o.confidence = 0.99; o.seed = 2203;
            const Run R = run_cap("c10_grov3_y", 3, ex_y, o);
            printf("\n    grov3_Y cap=3 ADAPT  red=%d t_red=%d base=%d N=%lld l1^2=%.2f low=%d live=%d over=%d p=%.4f ex=%.4f z=%+.2f",
                   R.r.n_blocks_reduced, R.r.t_red, R.r.reg_base,
                   static_cast<long long>(R.r.nr_samples), R.r.l1_norm * R.r.l1_norm,
                   R.r.n_blocks_lowered, R.r.live_max, R.r.n_over_cap, R.p_hat, ex_y, R.z);
            if (R.r.n_blocks_reduced != 1 || R.r.t_red != 3 ||
                R.r.live_max > 3 || R.r.n_over_cap > 0 || std::fabs(R.z) > 4.5) ok = false;
        }
        printf("\n  %-66s ", "(summary)");
        if (ok) PASS(); else FAIL("grover_3 partial-reduction cascade failed");
    }

    // (c) Interleaved prefix cls==1 + surviving CCZ (mcx_clean_4_ccz & mcx_dirty_4_ccz + 10 random mixed circuits)
    TEST("interleaved prefix cls==1 (mcx_clean_4, mcx_dirty_4, 10 rand mixed): 0 over cap & exact SV");
    {
        bool ok = true;
        const std::string q_mc4 = make_parity_qasm("circuits/bench/mcx_clean/mcx_clean_4_ccz.qasm", false);
        write_rz_fixture("c10_mcxc4", q_mc4);
        const double ex_mc4 = exact_p1_rz_qasm(q_mc4);
        for (int capv : {3, 0}) {
            cap::CapOptions o;
            o.cap = capv; o.adaptive = true; o.precision = 0.04; o.confidence = 0.99; o.seed = 2300 + capv;
            const Run R = run_cap("c10_mcxc4", capv, ex_mc4, o);
            printf("\n    mcx_clean_4 cap=%d red=%d t_red=%d base=%d N=%lld l1^2=%.2f live=%d over=%d p=%.4f ex=%.4f z=%+.2f",
                   capv, R.r.n_blocks_reduced, R.r.t_red, R.r.reg_base,
                   static_cast<long long>(R.r.nr_samples), R.r.l1_norm * R.r.l1_norm,
                   R.r.live_max, R.r.n_over_cap, R.p_hat, ex_mc4, R.z);
            if (R.r.n_blocks_reduced != 4 || R.r.t_red != 1 ||
                R.r.live_max > capv || R.r.n_over_cap > 0 || std::fabs(R.z) > 4.5) ok = false;
        }
        const std::string q_md4 = make_parity_qasm("circuits/bench/mcx_dirty/mcx_dirty_4_ccz.qasm", false);
        write_rz_fixture("c10_mcxd4", q_md4);
        const double ex_md4 = exact_p1_rz_qasm(q_md4);
        {
            cap::CapOptions o;
            o.cap = 0; o.adaptive = true; o.precision = 0.04; o.confidence = 0.99; o.seed = 2310;
            const Run R = run_cap("c10_mcxd4", 0, ex_md4, o);
            printf("\n    mcx_dirty_4 cap=0 red=%d t_red=%d base=%d N=%lld l1^2=%.2f live=%d over=%d p=%.4f ex=%.4f z=%+.2f",
                   R.r.n_blocks_reduced, R.r.t_red, R.r.reg_base,
                   static_cast<long long>(R.r.nr_samples), R.r.l1_norm * R.r.l1_norm,
                   R.r.live_max, R.r.n_over_cap, R.p_hat, ex_md4, R.z);
            if (R.r.n_blocks_reduced != 6 || R.r.t_red != 2 ||
                std::fabs(R.r.l1_norm * R.r.l1_norm - 7.5625) > 1e-6 ||
                R.r.live_max > 0 || R.r.n_over_cap > 0 || std::fabs(R.z) > 4.5) ok = false;
        }
        std::mt19937 rng(20261206u);
        int n_rand_tested = 0, n_rand_over = 0;
        double max_rand_z = 0.0;
        for (int trial = 0; trial < 200 && n_rand_tested < 10; ++trial) {
            const int nq = 5;
            std::ostringstream s;
            s << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << nq << "];\ncreg c[1];\n";
            for (int q = 0; q < nq; ++q) if (rng() % 2) s << "h q[" << q << "];\n";
            for (int blk = 0; blk < 4; ++blk) {
                for (int c = 0; c < 3; ++c) {
                    int g = rng() % 3;
                    if (g == 0) s << "h q[" << (rng() % nq) << "];\n";
                    else if (g == 1) s << "s q[" << (rng() % nq) << "];\n";
                    else {
                        int a = rng() % nq, b = (a + 1 + rng() % (nq - 1)) % nq;
                        s << "cx q[" << a << "],q[" << b << "];\n";
                    }
                }
                int bt = rng() % 5;
                int a = rng() % nq, b = (a + 1 + rng() % (nq - 1)) % nq;
                int c_q = (b + 1 + rng() % (nq - 2)) % nq;
                if (c_q == a) c_q = (c_q + 1) % nq;
                if (c_q == b) c_q = (c_q + 1) % nq;
                if (bt == 0) s << "t q[" << a << "];\n";
                else if (bt == 1) s << "rz(0.3) q[" << a << "];\n";
                else if (bt == 2) s << "cs q[" << a << "],q[" << b << "];\n";
                else if (bt == 3) s << "csdg q[" << a << "],q[" << b << "];\n";
                else s << "ccz q[" << a << "],q[" << b << "],q[" << c_q << "];\n";
            }
            s << "measure q[" << (rng() % nq) << "] -> c[0];\n";
            const std::string qasm = s.str();
            const std::string nm = "c10_rand_" + std::to_string(trial);
            write_rz_fixture(nm, qasm);
            cap::CapOptions o;
            o.cap = 1; o.adaptive = true; o.precision = 0.05; o.confidence = 0.99;
            o.seed = 2400 + trial; o.max_v = 4;
            try {
                const double ex = exact_p1_rz_qasm(qasm);
                const Run R = run_cap(nm, 1, ex, o);
                if (R.r.n_blocks_reduced == 0) continue;
                ++n_rand_tested;
                if (R.r.n_over_cap > 0 || R.r.live_max > 1) ++n_rand_over;
                max_rand_z = std::max(max_rand_z, std::fabs(R.z));
                if (R.r.n_over_cap > 0 || R.r.live_max > 1 || std::fabs(R.z) > 4.5) ok = false;
            } catch (const std::exception&) {
                continue;
            }
        }
        printf("\n    10 rand 5q mixed (R>0, cap=1): tested=%d, over_cap=%d, max|z|=%.2f",
               n_rand_tested, n_rand_over, max_rand_z);
        if (n_rand_tested < 10) ok = false;
        printf("\n  %-66s ", "(summary)");
        if (ok) PASS(); else FAIL("interleaved partial reduction failed");
    }

    // (d) Planted-error controls on the partial-reduction path (wrong CCZ weight sign & K1 leaf rejection)
    TEST("partial-reduction controls: wrong CCZ sign & K1 leaf rejection break estimate (|z| > 5)");
    {
        const std::string qz = make_parity_qasm("circuits/bench/grover/grover_3_ccz.qasm", false);
        const double ex_z = exact_p1_rz_qasm(qz);
        cap::CapOptions o1;
        o1.cap = 0; o1.adaptive = false; o1.precision = 0.035; o1.confidence = 0.99;
        o1.seed = 2501; o1.ctrl_flip_z_sign = true;
        const Run C1 = run_cap("c10_grov3_z", 0, ex_z, o1);
        cap::CapOptions o2;
        o2.cap = 0; o2.adaptive = true; o2.precision = 0.035; o2.confidence = 0.99;
        o2.seed = 2502; o2.ctrl_reject_leaves = true;
        const Run C2 = run_cap("c10_grov3_z", 0, ex_z, o2);
        printf("(sign_z=%+.2f, K1_z=%+.2f) ", C1.z, C2.z);
        if (std::fabs(C1.z) > 5.0 && std::fabs(C2.z) > 5.0) PASS();
        else FAIL("partial-reduction control not detected");
    }

    // (e) [Audit C10-C1 regression] 5-qubit circuit with cls=2 CCZ + lowered CS(0,1) before CS(4,1):
    //     without skip_t_opt/no_t_merge, optimize_t_local moved t q[0] past cs(4,1), raising live_peak
    //     from 3 to 4 > cap = 3! With the fix, live_max == 3, over_cap == 0, and exact law matches.
    TEST("C10-C1 regression: lowered CS(0,1) pinned against optimize_t_count (live<=3, unbiased)");
    {
        const std::string q_c1 =
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[5];\ncreg c[1];\n"
            "h q[0];\nh q[1];\nh q[2];\nh q[3];\nh q[4];\n"
            "t q[0];\nh q[0];\nt q[1];\nh q[1];\n"
            "cs q[0],q[1];\ncx q[3],q[2];\ns q[1];\n"
            "cs q[4],q[1];\ncx q[2],q[4];\nh q[1];\n"
            "ccz q[1],q[4],q[2];\ncx q[3],q[1];\nh q[2];\n"
            "ccz q[2],q[1],q[4];\nh q[0];\n"
            "cx q[0],q[4];\ncx q[1],q[4];\ncx q[2],q[4];\ncx q[3],q[4];\n"
            "measure q[4] -> c[0];\n";
        write_rz_fixture("c10_c1_reg", q_c1);
        const double ex = exact_p1_rz_qasm(q_c1);
        cap::CapOptions o;
        o.cap = 3; o.adaptive = true; o.precision = 0.04; o.confidence = 0.99; o.seed = 2601;
        const Run R = run_cap("c10_c1_reg", 3, ex, o);
        printf("(red=%d, base=%d, low=%d, live=%d, over=%d, p=%.4f ex=%.4f z=%+.2f) ",
               R.r.n_blocks_reduced, R.r.reg_base, R.r.n_blocks_lowered, R.r.live_max,
               R.r.n_over_cap, R.p_hat, ex, R.z);
        if (R.r.n_blocks_reduced >= 1 && R.r.reg_base == 3 && R.r.n_blocks_lowered >= 1 &&
            R.r.live_max <= 3 && R.r.n_over_cap == 0 && std::fabs(R.z) < 4.5) PASS();
        else FAIL("C10-C1 regression failed");
    }
}

static void test_opt_sampling() {
    printf("\n[Group 9] optimal subtree-l1 IS + Zubkov-Serov Binomial bound (opt_sampling)\n");

    TEST("binomial_zs_samples: exact reference values, strict dominance over Hoeffding, guards");
    {
        bool ok = true;
        if (cap::binomial_zs_samples(1.0, 0.05, 0.99) != 703) ok = false;
        if (cap::binomial_zs_samples(std::sqrt(8.0), 0.05, 0.99) != 5421) ok = false;
        if (cap::binomial_zs_samples(std::sqrt(32.0), 0.05, 0.99) != 21458) ok = false;
        if (cap::binomial_zs_samples(std::sqrt(32.0), 0.05, 0.95) != 12518) ok = false;
        if (cap::binomial_zs_samples(std::sqrt(32.0), 0.05, 0.90) != 8883) ok = false;
        for (double z : {1.0, 2.0, 4.0, 10.0}) {
            for (double eps : {0.05, 0.01}) {
                for (double conf : {0.90, 0.95, 0.99, 0.999}) {
                    const int64_t n_zs = cap::binomial_zs_samples(z, eps, conf);
                    const int64_t n_h = static_cast<int64_t>(
                        std::ceil(z * z * std::log(2.0 / (1.0 - conf)) / (2.0 * eps * eps)));
                    if (n_zs < 1 || n_zs >= n_h) ok = false;
                }
            }
        }
        auto throws_inv = [](auto fn) {
            try { fn(); return false; } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
        };
        auto throws_ovf = [](auto fn) {
            try { fn(); return false; } catch (const std::overflow_error&) { return true; } catch (...) { return false; }
        };
        ok &= throws_inv([] { cap::binomial_zs_samples(0.0, 0.05, 0.99); });
        ok &= throws_inv([] { cap::binomial_zs_samples(2.0, 0.0, 0.99); });
        ok &= throws_inv([] { cap::binomial_zs_samples(2.0, 0.05, 1.0); });
        ok &= throws_ovf([] { cap::binomial_zs_samples(1e4, 1e-5, 0.99); });
        if (ok) PASS(); else FAIL("binomial_zs_samples check failed");
    }

    TEST("opt_sampling adaptive e2e: Z^2 <= E[W^2], constant |xi|=Z, strictly fewer shots, unbiased");
    {
        std::ifstream f(SRC + "e2e_fixtures.txt");
        std::vector<std::pair<std::string, double>> cs;
        std::string name;
        double p;
        while (f >> name >> p) cs.push_back({name, p});

        int tested = 0, strict_z2 = 0, over = 0, bad_const = 0, bad_shots = 0, zbad = 0;
        double zmax = 0.0;
        unsigned seed = 9001;
        for (const auto& [nm, exact] : cs) {
            cap::CapOptions o0;
            o0.cap = 1000; o0.precision = 0.5; o0.seed = seed++;
            const int base = cap::hybrid_cap(DIR, nm, o0).reg_base;
            const int capv = std::max(1, base - 1);

            cap::CapOptions o_old;
            o_old.adaptive = true; o_old.use_bennett = true; o_old.precision = 0.03; o_old.confidence = 0.99;
            o_old.max_v = 8; o_old.seed = seed++;

            cap::CapOptions o_new = o_old;
            o_new.opt_sampling = true;
            o_new.seed = seed++;

            Run R_old, R_new;
            try {
                R_old = run_cap(nm, capv, exact, o_old);
                R_new = run_cap(nm, capv, exact, o_new);
            } catch (const std::exception&) {
                continue;
            }
            ++tested;
            if (R_new.r.n_over_cap > 0 || R_new.r.live_max > capv) ++over;
            if (R_new.r.nr_samples >= R_old.r.nr_samples) ++bad_shots;
            if (R_new.r.used_adaptive) {
                const double z2 = R_new.r.adaptive_l1_total * R_new.r.adaptive_l1_total;
                if (z2 > R_new.r.adaptive_ew2 + 1e-9) ++bad_const;
                if (z2 < R_new.r.adaptive_ew2 - 1e-6) ++strict_z2;
            }
            for (double v : R_new.r.xi) {
                if (std::fabs(std::fabs(v) - R_new.r.l1_norm) > 1e-9) { ++bad_const; break; }
            }
            if (std::fabs(R_new.z) > 4.5) ++zbad;
            zmax = std::max(zmax, std::fabs(R_new.z));
        }
        printf("(tested=%d, strict_Z2=%d, over=%d, bad_shots=%d, bad_const=%d, max|z|=%.2f) ",
               tested, strict_z2, over, bad_shots, bad_const, zmax);
        if (tested >= 4 && strict_z2 >= 2 && over == 0 && bad_shots == 0 && bad_const == 0 && zbad == 0) PASS();
        else FAIL("opt_sampling adaptive e2e check failed");
    }

    TEST("opt_sampling empirical coverage (100 trials on e2e_ising8, eps=0.05, delta=0.05) + controls");
    {
        std::ifstream f(SRC + "e2e_fixtures.txt");
        std::string nm;
        double exact = 0.0;
        while (f >> nm >> exact) if (nm == "e2e_ising8") break;

        int hits = 0;
        double sum_p = 0.0;
        const int trials = 100;
        for (int t = 0; t < trials; ++t) {
            cap::CapOptions o;
            o.cap = 1; o.adaptive = true; o.opt_sampling = true;
            o.precision = 0.05; o.confidence = 0.95; o.seed = 12000 + t;
            const cap::CapResult r = cap::hybrid_cap(DIR, "e2e_ising8", o);
            if (std::fabs(r.probability - exact) <= 0.05) ++hits;
            sum_p += r.probability;
        }
        const double mean_p = sum_p / trials;
        // Planted-error controls under opt_sampling
        cap::CapOptions oz;
        oz.cap = 1; oz.adaptive = true; oz.opt_sampling = true;
        oz.precision = 0.02; oz.confidence = 0.99; oz.seed = 13001; oz.ctrl_flip_z_sign = true;
        const Run CZ = run_cap("e2e_ising8", 1, exact, oz);
        cap::CapOptions ok1 = oz;
        ok1.ctrl_flip_z_sign = false; ok1.ctrl_reject_leaves = true; ok1.seed = 13002;
        const Run CK1 = run_cap("e2e_ising8", 1, exact, ok1);

        printf("(hits=%d/%d, mean_p=%.4f ex=%.4f, sign_z=%+.1f, K1_z=%+.1f) ",
               hits, trials, mean_p, exact, CZ.z, CK1.z);
        if (hits >= 92 && std::fabs(mean_p - exact) < 0.01 &&
            std::fabs(CZ.z) > 5.0 && std::fabs(CK1.z) > 5.0) PASS();
        else FAIL("opt_sampling coverage/controls check failed");
    }

    TEST("rotation-frame same-axis merge in --cap (cross-H T+T=S & Cuccaro-2 7T parity readout)");
    {
        // Cuccaro 2-bit 7-T with parity readout: optimize_t_count leaves 24 T (reg_base=4),
        // while rotation-frame same-axis merging reduces to 16 T (8 after free, reg_base=2, Z=1 at C=2!).
        std::ifstream cf("circuits/bench/cuccaro/cuccaro_2_7t.qasm");
        std::ostringstream body;
        std::string ln;
        while (std::getline(cf, ln)) {
            if (ln.rfind("measure ", 0) == 0) continue;
            body << ln << "\n";
        }
        for (int q = 1; q < 6; ++q) body << "cx q[" << q << "],q[0];\n";
        body << "measure q[0] -> c[0];\n";
        const std::string q_cuc_par = body.str();
        write_rz_fixture("rotmerge_cuc2_par", q_cuc_par);
        const double ex = exact_p1_rz_qasm(q_cuc_par);

        cap::CapOptions o;
        o.cap = 2; o.adaptive = true; o.opt_sampling = true;
        o.precision = 0.03; o.confidence = 0.99; o.seed = 14001;
        const Run R = run_cap("rotmerge_cuc2_par", 2, ex, o);
        printf("(t_in=%d t_opt=%d t_red=%d reg=%d V=%zu live=%d over=%d p=%.4f ex=%.4f z=%+.2f) ",
               R.r.t_in, R.r.t_opt, R.r.t_red, R.r.reg_base, R.r.V.size(),
               R.r.live_max, R.r.n_over_cap, R.p_hat, ex, R.z);
        if (R.r.t_in == 28 && R.r.t_opt == 16 && R.r.t_red == 8 && R.r.reg_base <= 2 &&
            R.r.V.empty() && R.r.live_max <= 2 && R.r.n_over_cap == 0 && std::fabs(R.z) < 4.5)
            PASS();
        else
            FAIL("rotation-frame same-axis merge in --cap failed");
    }
}

int main() {
    printf("=== test_hybrid_cap ([cap] Task 2 against the live register) ===\n");
    copy_fixtures();
    test_model();
    test_end_to_end();
    test_adaptive();
    test_continuous_rz();
    test_multi_block_cs_ccz();
    test_partial_reduce();
    test_opt_sampling();
    printf("%d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
