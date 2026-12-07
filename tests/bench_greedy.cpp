// bench_greedy.cpp — Micro-benchmark for greedy weight-reduction optimizer.
// [OPT FORK] Directly measures greedy() and random_greedy() performance
// with synthetic Pauli arrays of controlled sizes.

#include "../src/pbc_compiler.h"

#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

// Generate a random PauliOperator with given n = q_count + t_count.
static PauliOperator random_pauli(int n, std::mt19937& rng) {
    std::uniform_int_distribution<int> bit(0, 1);
    std::vector<uint8_t> bv(2 * n + 1);
    for (int i = 0; i < 2 * n; ++i)
        bv[i] = bit(rng);
    bv[2 * n] = bit(rng);
    return PauliOperator(bv);
}

// Time greedy() with given parameters, return microseconds.
static double bench_greedy_call(int q_count, int t_count, int n_prev,
                                int order, int repeats, unsigned seed) {
    int n = q_count + t_count;
    std::mt19937 rng(seed);

    // Build pipc_Paulis: q_count initial Z-stabilizers + n_prev previous Paulis.
    std::vector<PauliOperator> pipc_Paulis;
    std::vector<int> pipc_outcomes;
    for (int i = 0; i < q_count; ++i) {
        std::vector<uint8_t> bv(2 * n + 1, 0);
        bv[n + i] = 1;  // Z_i
        pipc_Paulis.emplace_back(bv);
        pipc_outcomes.push_back(0);
    }
    for (int i = 0; i < n_prev; ++i) {
        pipc_Paulis.push_back(random_pauli(n, rng));
        pipc_outcomes.push_back(rng() & 1);
    }

    // Generate several current_Paulis to average over.
    std::vector<PauliOperator> currents;
    for (int r = 0; r < repeats; ++r)
        currents.push_back(random_pauli(n, rng));

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < repeats; ++r) {
        volatile auto result = greedy(q_count, t_count, pipc_Paulis,
                                       pipc_outcomes, currents[r], order);
        (void)result;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / repeats;
}

// Time random_greedy() similarly.
static double bench_random_greedy_call(int q_count, int t_count, int n_prev,
                                       int order, int repeats, unsigned seed) {
    int n = q_count + t_count;
    std::mt19937 rng(seed);

    std::vector<PauliOperator> pipc_Paulis;
    std::vector<int> pipc_outcomes;
    for (int i = 0; i < q_count; ++i) {
        std::vector<uint8_t> bv(2 * n + 1, 0);
        bv[n + i] = 1;
        pipc_Paulis.emplace_back(bv);
        pipc_outcomes.push_back(0);
    }
    for (int i = 0; i < n_prev; ++i) {
        pipc_Paulis.push_back(random_pauli(n, rng));
        pipc_outcomes.push_back(rng() & 1);
    }

    std::vector<PauliOperator> currents;
    for (int r = 0; r < repeats; ++r)
        currents.push_back(random_pauli(n, rng));

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < repeats; ++r) {
        std::mt19937 shot_rng(seed + r);
        volatile auto result = random_greedy(q_count, t_count, pipc_Paulis,
                                             pipc_outcomes, currents[r], order,
                                             shot_rng);
        (void)result;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / repeats;
}

int main() {
    printf("=== Greedy optimizer micro-benchmark ===\n\n");

    unsigned seed = 42;

    // --- Section 1: greedy() scaling with n_prev ---
    printf("--- greedy() scaling with n_prev (q=4, t=8, order=1) ---\n");
    printf("  %-12s  %10s\n", "n_prev", "us/call");
    for (int np : {2, 5, 10, 15, 20, 30, 40, 50}) {
        double us = bench_greedy_call(4, 8, np, 1, 200, seed);
        printf("  %-12d  %10.1f\n", np, us);
    }

    printf("\n--- greedy() scaling with n_prev (q=4, t=8, order=2) ---\n");
    printf("  %-12s  %10s\n", "n_prev", "us/call");
    for (int np : {2, 5, 10, 15, 20, 30}) {
        int reps = (np <= 15) ? 200 : 50;
        double us = bench_greedy_call(4, 8, np, 2, reps, seed);
        printf("  %-12d  %10.1f\n", np, us);
    }

    // --- Section 2: greedy() scaling with t_count ---
    printf("\n--- greedy() scaling with t_count (q=4, n_prev=20, order=1) ---\n");
    printf("  %-12s  %10s\n", "t_count", "us/call");
    for (int t : {4, 8, 12, 16, 20}) {
        double us = bench_greedy_call(4, t, 20, 1, 200, seed);
        printf("  %-12d  %10.1f\n", t, us);
    }

    // --- Section 3: random_greedy() ---
    printf("\n--- random_greedy() scaling with n_prev (q=4, t=8, order=1) ---\n");
    printf("  %-12s  %10s\n", "n_prev", "us/call");
    for (int np : {2, 5, 10, 15, 20, 30, 40, 50}) {
        double us = bench_random_greedy_call(4, 8, np, 1, 200, seed);
        printf("  %-12d  %10.1f\n", np, us);
    }

    printf("\n--- random_greedy() scaling with n_prev (q=4, t=8, order=2) ---\n");
    printf("  %-12s  %10s\n", "n_prev", "us/call");
    for (int np : {2, 5, 10, 15, 20, 30}) {
        int reps = (np <= 15) ? 200 : 50;
        double us = bench_random_greedy_call(4, 8, np, 2, reps, seed);
        printf("  %-12d  %10.1f\n", np, us);
    }

    printf("\nDone.\n");
    return 0;
}
