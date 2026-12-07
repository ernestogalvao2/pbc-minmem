// benchmark.cpp — Comprehensive benchmark reproducing paper examples.
// Outputs structured results for the LaTeX report.

#include "../src/pbc_compiler.h"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static const std::string BASE = "../circuits/";

// ─── helpers ───

double now_ms() {
    return 0; // placeholder; we measure wall time around calls
}

struct TimedPbcResult {
    PbcResult result;
    double wall_ms;
};

struct TimedHybridResult {
    HybridPbcResult result;
    double wall_ms;
};

TimedPbcResult timed_run_pbc(const std::string& dir, const std::string& circ,
                              int shots, bool dummy, int go, unsigned seed) {
    auto t0 = std::chrono::steady_clock::now();
    PbcResult r = run_pbc(dir, circ, "MSI_bench", "Out_bench", "Res_bench",
                          shots, 0, dummy, go, seed);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {r, ms};
}

TimedHybridResult timed_hybrid_pbc(const std::string& dir, const std::string& circ,
                                    int go, int vq, double prec, double cl, unsigned seed) {
    auto t0 = std::chrono::steady_clock::now();
    HybridPbcResult r = hybrid_pbc(dir, circ, "MSI_bench", "Res_bench",
                                    go, vq, prec, cl, seed);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {r, ms};
}

void print_sep() { std::cout << std::string(72, '-') << "\n"; }

// ─── Correctness: check histogram against expected distribution ───

bool check_distribution(const std::map<std::string, int>& hist,
                        const std::map<std::string, double>& expected,
                        int shots, double tol = 0.05) {
    bool ok = true;
    for (const auto& [outcome, exp_prob] : expected) {
        int count = 0;
        auto it = hist.find(outcome);
        if (it != hist.end()) count = it->second;
        double obs_prob = static_cast<double>(count) / shots;
        if (std::abs(obs_prob - exp_prob) > tol) {
            std::cout << "  WARN: " << outcome << " expected " << exp_prob
                      << " got " << obs_prob << "\n";
            ok = false;
        }
    }
    return ok;
}

// ═══════════════════════════════════════════════════════════════════
int main() {
    std::cout << std::fixed << std::setprecision(4);

    const int SHOTS = 1024;
    const int GO = 1;
    const unsigned SEED = 12345;

    // Expected probabilities from the paper
    const double p0_toy1 = 0.5 + std::sqrt(2.0) / 4.0;  // ~0.8536
    const double p1_toy1 = 0.5 - std::sqrt(2.0) / 4.0;  // ~0.1464

    // ═══════════════════════════════════════════════════════════
    // SECTION 1: Correctness tests (Task 1)
    // ═══════════════════════════════════════════════════════════

    std::cout << "================================================================\n";
    std::cout << " SECTION 1: Task 1 Correctness (statevector simulation)\n";
    std::cout << "================================================================\n\n";

    // --- Toy1 ---
    {
        std::string dir = BASE + "ToyExample1/";
        auto [res, ms] = timed_run_pbc(dir, "Toy1-input", SHOTS, false, GO, SEED);
        std::cout << "Toy1 (1q, 1T) — " << SHOTS << " shots, " << ms << " ms\n";
        std::cout << "  Resources: q=" << res.q_count << " t=" << res.t_count
                  << " cx=" << res.cx_count << " hs=" << res.hs_count << "\n";
        std::cout << "  Histogram: ";
        for (auto& [k, v] : res.histogram)
            std::cout << k << ":" << v << " ";
        std::cout << "\n";
        bool ok = check_distribution(res.histogram,
                                      {{"0", p0_toy1}, {"1", p1_toy1}}, SHOTS);
        std::cout << "  Correctness: " << (ok ? "PASS" : "FAIL") << "\n\n";
    }

    // --- Toy2 ---
    {
        std::string dir = BASE + "ToyExample2/";
        auto [res, ms] = timed_run_pbc(dir, "Toy2-input", SHOTS, false, GO, SEED);
        std::cout << "Toy2 (2q, 2T) — " << SHOTS << " shots, " << ms << " ms\n";
        std::cout << "  Resources: q=" << res.q_count << " t=" << res.t_count
                  << " cx=" << res.cx_count << " hs=" << res.hs_count << "\n";
        std::cout << "  Histogram: ";
        for (auto& [k, v] : res.histogram)
            std::cout << k << ":" << v << " ";
        std::cout << "\n";
        bool ok = check_distribution(res.histogram,
                                      {{"00", p0_toy1}, {"11", p1_toy1}}, SHOTS);
        std::cout << "  Correctness: " << (ok ? "PASS" : "FAIL") << "\n\n";
    }

    // --- Toffoli0–7 (deterministic) ---
    {
        std::string dir = BASE + "ToyExample3/";
        // Input states (via H·S²·H = X bit flips) in cr[2]cr[1]cr[0] order:
        // Toffoli0:|000⟩→|000⟩  Toffoli1:|001⟩→|001⟩  Toffoli2:|010⟩→|010⟩
        // Toffoli3:|100⟩→|100⟩  Toffoli4:|011⟩→|011⟩  Toffoli5:|101⟩→|101⟩
        // Toffoli6:|110⟩→|111⟩  Toffoli7:|111⟩→|110⟩
        std::string expected_outputs[] = {
            "000", "001", "010", "100", "011", "101", "111", "110"
        };
        std::cout << "Toffoli gate decompositions (3q, 7T) — " << SHOTS << " shots each\n";
        for (int i = 0; i < 8; ++i) {
            std::string circ = "Toffoli" + std::to_string(i);
            auto [res, ms] = timed_run_pbc(dir, circ, SHOTS, false, GO, SEED);
            // Check deterministic output
            bool ok = (res.histogram.size() == 1 &&
                       res.histogram.begin()->first == expected_outputs[i] &&
                       res.histogram.begin()->second == SHOTS);
            std::cout << "  " << circ << ": ";
            for (auto& [k, v] : res.histogram)
                std::cout << k << ":" << v << " ";
            std::cout << " (" << ms << " ms) "
                      << (ok ? "PASS" : "FAIL") << "\n";
        }
        std::cout << "\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 2: Correctness tests (Task 2 — Hybrid PBC)
    // ═══════════════════════════════════════════════════════════

    std::cout << "================================================================\n";
    std::cout << " SECTION 2: Task 2 Correctness (hybrid PBC)\n";
    std::cout << "================================================================\n\n";

    // Toy2-hybrid vq=1: P(σ=1) = 1/2 - √2/4 ≈ 0.1464
    {
        std::string dir = BASE + "ToyExample2/";
        auto [res, ms] = timed_hybrid_pbc(dir, "Toy2-input-hybrid", GO, 1, 0.05, 0.99, SEED);
        std::cout << "Toy2-hybrid (vq=1, prec=0.05) — "
                  << res.nr_samples << " samples, " << ms << " ms\n";
        std::cout << "  P(estimate) = " << res.probability
                  << "  (exact = " << p1_toy1 << ")\n";
        double err = std::abs(res.probability - p1_toy1);
        std::cout << "  |error| = " << err
                  << (err < 0.05 * p1_toy1 ? "  PASS" : "  FAIL") << "\n\n";
    }

    // Toffoli0-hybrid vq=1: P(σ₃=1) = 0 (input |000⟩, Toffoli gives |000⟩)
    {
        std::string dir = BASE + "ToyExample3/";
        auto [res, ms] = timed_hybrid_pbc(dir, "Toffoli0-hybrid", GO, 1, 0.1, 0.99, SEED);
        std::cout << "Toffoli0-hybrid (vq=1, prec=0.1) — "
                  << res.nr_samples << " samples, " << ms << " ms\n";
        std::cout << "  P(estimate) = " << res.probability
                  << "  (exact = 0.0)\n";
        std::cout << "  |error| = " << std::abs(res.probability)
                  << (std::abs(res.probability) < 0.15 ? "  PASS" : "  FAIL") << "\n\n";
    }

    // Toffoli6-hybrid vq=1: P(σ₃=1) = 1 (input |110⟩, Toffoli gives |111⟩)
    {
        std::string dir = BASE + "ToyExample3/";
        auto [res, ms] = timed_hybrid_pbc(dir, "Toffoli6-hybrid", GO, 1, 0.1, 0.99, SEED);
        std::cout << "Toffoli6-hybrid (vq=1, prec=0.1) — "
                  << res.nr_samples << " samples, " << ms << " ms\n";
        std::cout << "  P(estimate) = " << res.probability
                  << "  (exact = 1.0)\n";
        double err = std::abs(res.probability - 1.0);
        std::cout << "  |error| = " << err
                  << (err < 0.15 ? "  PASS" : "  FAIL") << "\n\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 3: Performance scaling (Task 1, C++ only)
    // ═══════════════════════════════════════════════════════════

    std::cout << "================================================================\n";
    std::cout << " SECTION 3: Performance scaling (Task 1, varying shots)\n";
    std::cout << "================================================================\n\n";

    int shot_counts[] = {256, 1024, 4096, 16384};

    // Toy1
    std::cout << "Toy1 scaling:\n";
    for (int s : shot_counts) {
        auto [res, ms] = timed_run_pbc(BASE + "ToyExample1/", "Toy1-input",
                                        s, false, GO, SEED);
        std::cout << "  shots=" << s << "  time=" << ms << " ms"
                  << "  per_shot=" << (ms / s) << " ms\n";
    }
    std::cout << "\n";

    // Toy2
    std::cout << "Toy2 scaling:\n";
    for (int s : shot_counts) {
        auto [res, ms] = timed_run_pbc(BASE + "ToyExample2/", "Toy2-input",
                                        s, false, GO, SEED);
        std::cout << "  shots=" << s << "  time=" << ms << " ms"
                  << "  per_shot=" << (ms / s) << " ms\n";
    }
    std::cout << "\n";

    // Toffoli0
    std::cout << "Toffoli0 scaling:\n";
    for (int s : shot_counts) {
        auto [res, ms] = timed_run_pbc(BASE + "ToyExample3/", "Toffoli0",
                                        s, false, GO, SEED);
        std::cout << "  shots=" << s << "  time=" << ms << " ms"
                  << "  per_shot=" << (ms / s) << " ms\n";
    }
    std::cout << "\n";

    // ═══════════════════════════════════════════════════════════
    // SECTION 4: Dummy vs Statevector comparison
    // ═══════════════════════════════════════════════════════════

    std::cout << "================================================================\n";
    std::cout << " SECTION 4: Dummy vs Statevector simulation\n";
    std::cout << "================================================================\n\n";

    struct CircInfo { std::string dir; std::string name; };
    CircInfo circs[] = {
        {BASE + "ToyExample1/", "Toy1-input"},
        {BASE + "ToyExample2/", "Toy2-input"},
        {BASE + "ToyExample3/", "Toffoli0"},
    };

    for (auto& c : circs) {
        auto [rd, md] = timed_run_pbc(c.dir, c.name, 4096, true, GO, SEED);
        auto [rs, ms_s] = timed_run_pbc(c.dir, c.name, 4096, false, GO, SEED);
        std::cout << c.name << " (4096 shots):\n"
                  << "  Dummy:      " << md << " ms\n"
                  << "  Statevector: " << ms_s << " ms\n"
                  << "  Ratio:      " << (ms_s / md) << "x\n\n";
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION 5: Hybrid precision scaling
    // ═══════════════════════════════════════════════════════════

    std::cout << "================================================================\n";
    std::cout << " SECTION 5: Hybrid PBC precision scaling\n";
    std::cout << "================================================================\n\n";

    double precisions[] = {0.1, 0.05, 0.02, 0.01};

    std::cout << "Toy2-hybrid (vq=1):\n";
    for (double p : precisions) {
        auto [res, ms] = timed_hybrid_pbc(BASE + "ToyExample2/", "Toy2-input-hybrid",
                                           GO, 1, p, 0.99, SEED);
        std::cout << "  prec=" << p << "  samples=" << res.nr_samples
                  << "  P=" << res.probability << "  time=" << ms << " ms\n";
    }
    std::cout << "\n";

    std::cout << "Toffoli0-hybrid (vq=1):\n";
    for (double p : precisions) {
        auto [res, ms] = timed_hybrid_pbc(BASE + "ToyExample3/", "Toffoli0-hybrid",
                                           GO, 1, p, 0.99, SEED);
        std::cout << "  prec=" << p << "  samples=" << res.nr_samples
                  << "  P=" << res.probability << "  time=" << ms << " ms\n";
    }
    std::cout << "\n";

    // Toffoli0-hybrid with varying virtual qubits (prec=0.05)
    std::cout << "Toffoli0-hybrid, varying vq (prec=0.05):\n";
    for (int vq = 1; vq <= 3; ++vq) {
        auto [res, ms] = timed_hybrid_pbc(BASE + "ToyExample3/", "Toffoli0-hybrid",
                                           GO, vq, 0.05, 0.99, SEED);
        std::cout << "  vq=" << vq << "  l1=" << res.l1_norm
                  << "  samples=" << res.nr_samples
                  << "  P=" << res.probability << "  time=" << ms << " ms\n";
    }
    std::cout << "\n";

    std::cout << "================================================================\n";
    std::cout << " BENCHMARK COMPLETE\n";
    std::cout << "================================================================\n";

    return 0;
}
