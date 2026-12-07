// bench_bitmatrix.cpp — direct micro-benchmark of BitMatrix nullspace vs
// the old vector<vector<int>> approach, on the exact same data.
// [OPT FORK]

#include "../src/pauli_operator.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

// Old nullspace implementation (vector<vector<int>>) for comparison.
static std::vector<int> nullspace_old(std::vector<std::vector<int>>& matrix) {
    int n_rows = static_cast<int>(matrix.size());
    int total_cols = static_cast<int>(matrix[0].size());
    int t_count = (total_cols - 2) / 3;
    int sel_cols = 2 * t_count;

    std::vector<int> track_rc(sel_cols, -1);
    std::vector<int> used_columns;
    std::vector<bool> unused(sel_cols, true);

    for (int r = 0; r < n_rows - 1; ++r) {
        for (int c = 0; c < sel_cols; ++c) {
            if (matrix[r][c] == 1) {
                track_rc[c] = r;
                unused[c] = false;
                used_columns.push_back(c);
                break;
            }
        }
    }

    for (int c1 : used_columns) {
        if (matrix.back()[c1] == 1) {
            for (int c2 = 0; c2 < total_cols; ++c2)
                matrix.back()[c2] = (matrix.back()[c2] + matrix[track_rc[c1]][c2]) % 2;
        }
    }

    bool all_zero = true;
    for (int c = 0; c < sel_cols; ++c) {
        if (matrix.back()[c] != 0) { all_zero = false; break; }
    }

    if (all_zero) {
        std::vector<int> kernel(
            matrix.back().begin() + sel_cols + 1,
            matrix.back().begin() + sel_cols + 1 + n_rows);
        matrix.pop_back();
        return kernel;
    } else {
        int flagged = -1;
        for (int c = 0; c < sel_cols; ++c) {
            if (unused[c] && matrix.back()[c] == 1) {
                flagged = c;
                break;
            }
        }

        for (int r = 0; r < n_rows - 1; ++r) {
            if (matrix[r][flagged] == 1) {
                for (int c = 0; c < total_cols; ++c)
                    matrix[r][c] = (matrix[r][c] + matrix.back()[c]) % 2;
            }
        }
        return {};
    }
}

// Build a random is_independent scenario: add rows one by one,
// calling nullspace after each. This mimics the PBC compilation loop.
// Returns total time in seconds.
static double bench_old(int t_count, int n_rows, int n_iters, unsigned seed) {
    int total_cols = 3 * t_count + 2;
    int sel_cols = 2 * t_count;
    std::mt19937 rng(seed);

    auto t0 = std::chrono::steady_clock::now();

    for (int iter = 0; iter < n_iters; ++iter) {
        std::vector<std::vector<int>> M;

        for (int r = 0; r < n_rows; ++r) {
            std::vector<int> row(total_cols, 0);
            // Random symplectic part
            for (int c = 0; c < sel_cols; ++c)
                row[c] = rng() % 2;
            // Sign bit
            row[sel_cols] = rng() % 2;
            // Tracking: unit vector at position (sel_cols + 1 + r)
            if (sel_cols + 1 + r < total_cols)
                row[sel_cols + 1 + r] = 1;
            M.push_back(std::move(row));

            if (M.size() > 1)
                nullspace_old(M);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

static double bench_bitmatrix(int t_count, int n_rows, int n_iters, unsigned seed) {
    int total_cols = 3 * t_count + 2;
    int sel_cols = 2 * t_count;
    std::mt19937 rng(seed);

    auto t0 = std::chrono::steady_clock::now();

    for (int iter = 0; iter < n_iters; ++iter) {
        BitMatrix M(total_cols);

        for (int r_idx = 0; r_idx < n_rows; ++r_idx) {
            int r = M.push_row();
            for (int c = 0; c < sel_cols; ++c)
                M.set(r, c, rng() % 2);
            M.set(r, sel_cols, rng() % 2);
            if (sel_cols + 1 + r_idx < total_cols)
                M.set(r, sel_cols + 1 + r_idx, 1);

            if (M.num_rows() > 1)
                nullspace(M);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

int main() {
    std::cout << "\n=== BitMatrix vs vector<vector<int>> nullspace micro-benchmark ===\n\n";

    struct Config {
        int t_count;
        int n_rows;   // rows added per iteration (simulates nr_mmts)
        int n_iters;  // number of full PBC compilations
    };

    std::vector<Config> configs = {
        { 6,  6, 100000},  // Toffoli-class
        {10, 10,  50000},
        {15, 15,  20000},
        {20, 20,  10000},
        {30, 30,   5000},
        {40, 40,   2000},
        {50, 50,   1000},
    };

    printf("%-20s  %10s  %10s  %8s\n",
           "t_count (rows)", "old (s)", "BitMatrix (s)", "speedup");
    printf("%s\n", std::string(56, '-').c_str());

    for (auto& cfg : configs) {
        char label[32];
        snprintf(label, sizeof(label), "t=%d (%d rows)", cfg.t_count, cfg.n_rows);

        double old_time = bench_old(cfg.t_count, cfg.n_rows, cfg.n_iters, 42);
        double new_time = bench_bitmatrix(cfg.t_count, cfg.n_rows, cfg.n_iters, 42);

        printf("%-20s  %10.4f  %10.4f  %7.1fx\n",
               label, old_time, new_time, old_time / new_time);
    }

    std::cout << "\nDone.\n";
    return 0;
}
