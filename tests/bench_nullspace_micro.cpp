// bench_nullspace_micro.cpp — Direct micro-benchmark for nullspace() changes.
// Compares the optimized nullspace (first_set_bit scan + no back-sub)
// against the old approach (column scan + back-sub) on the same random inputs.
// [OPT FORK]

#include "../src/pauli_operator.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// ---------- Reference implementation (old nullspace: column scan + back-sub) ----------

static std::vector<int> nullspace_old(BitMatrix& matrix) {
    int n_rows     = matrix.num_rows();
    int total_cols = matrix.num_cols();
    int t_count    = (total_cols - 2) / 3;
    int sel_cols   = 2 * t_count;
    int last       = n_rows - 1;

    if (matrix.col_to_row_.empty())
        matrix.col_to_row_.assign(sel_cols, -1);

    for (int r = 0; r < last; ++r) {
        if (matrix.pivot_col_[r] < 0) {
            int c = matrix.first_set_bit(r, 0, sel_cols);
            if (c >= 0) { matrix.pivot_col_[r] = c; matrix.col_to_row_[c] = r; }
        }
    }

    // Old forward scan: check every column
    for (int c = 0; c < sel_cols; ++c) {
        if (matrix.col_to_row_[c] >= 0 && matrix.get(last, c))
            matrix.xor_row(last, matrix.col_to_row_[c]);
    }

    if (matrix.is_zero_prefix(last, sel_cols)) {
        auto kernel = matrix.extract(last, sel_cols + 1, n_rows);
        matrix.pop_back();
        return kernel;
    } else {
        int flagged = matrix.first_set_bit(last, 0, sel_cols);
        matrix.pivot_col_[last] = flagged;
        matrix.col_to_row_[flagged] = last;
        // Old back-substitution
        for (int r = 0; r < last; ++r)
            if (matrix.get(r, flagged))
                matrix.xor_row(r, last);
        return {};
    }
}

// ---------- Benchmark harness ----------

// Build a sequence of t random magic-qubit Pauli rows.
// Returns a vector of BitMatrix + tracker-col initial state ready for is_independent.
// We drive the BitMatrix directly to isolate nullspace cost.

static void run_sequence_with(
    int t_count, const std::vector<std::vector<uint64_t>>& rows_data,
    bool use_old, int& dep_count_out)
{
    int total_cols = 3 * t_count + 2;
    int sel_cols   = 2 * t_count;
    BitMatrix M(total_cols);
    M.col_to_row_.assign(sel_cols, -1);
    dep_count_out = 0;
    int n_independent = 0;

    for (int k = 0; k < t_count; ++k) {
        // Append the pre-built row data
        int r = M.push_row();
        M.rows_[r] = rows_data[k];
        // Set tracking bit: column sel_cols+1+position
        int pos = n_independent;
        if (pos < t_count)
            M.set(r, sel_cols + 1 + pos, 1);

        std::vector<int> kernel;
        if (use_old)
            kernel = nullspace_old(M);
        else
            kernel = nullspace(M);

        if (kernel.empty())
            ++n_independent;
        else
            ++dep_count_out;
    }
}

// Pre-generate dense random rows (50% bit density).
static std::vector<std::vector<uint64_t>> generate_rows_dense(int t_count, unsigned seed) {
    int total_cols = 3 * t_count + 2;
    int n_words    = (total_cols + 63) / 64;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint64_t> word_dist(0, ~uint64_t(0));

    std::vector<std::vector<uint64_t>> rows(t_count, std::vector<uint64_t>(n_words, 0));
    for (int k = 0; k < t_count; ++k) {
        int sel_cols   = 2 * t_count;
        int full_words = sel_cols / 64;
        int rem        = sel_cols % 64;
        for (int w = 0; w < full_words; ++w)
            rows[k][w] = word_dist(rng);
        if (rem > 0)
            rows[k][full_words] = word_dist(rng) & ((uint64_t(1) << rem) - 1);
        if (rng() & 1)
            rows[k][sel_cols / 64] |= uint64_t(1) << (sel_cols % 64);
    }
    return rows;
}

// Pre-generate sparse rows: exactly `weight` random bits set in xz portion.
// Simulates real magic Paulis (typical magic_weight = 2-5).
static std::vector<std::vector<uint64_t>> generate_rows_sparse(
    int t_count, int weight, unsigned seed)
{
    int total_cols = 3 * t_count + 2;
    int n_words    = (total_cols + 63) / 64;
    int sel_cols   = 2 * t_count;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> col_dist(0, sel_cols - 1);

    std::vector<std::vector<uint64_t>> rows(t_count, std::vector<uint64_t>(n_words, 0));
    for (int k = 0; k < t_count; ++k) {
        // Set exactly `weight` distinct bits in [0, sel_cols)
        int set_count = 0;
        while (set_count < weight) {
            int c = col_dist(rng);
            uint64_t& word = rows[k][c / 64];
            uint64_t   bit = uint64_t(1) << (c % 64);
            if (!(word & bit)) { word |= bit; ++set_count; }
        }
        if (rng() & 1)
            rows[k][sel_cols / 64] |= uint64_t(1) << (sel_cols % 64);
    }
    return rows;
}


using RowGen = std::vector<std::vector<uint64_t>> (*)(int, unsigned);

static double time_sequences(int t_count, int n_seq, bool use_old, RowGen gen) {
    std::vector<std::vector<std::vector<uint64_t>>> all_rows(n_seq);
    for (int s = 0; s < n_seq; ++s)
        all_rows[s] = gen(t_count, s * 999983u + 7u);

    auto t0 = std::chrono::high_resolution_clock::now();
    volatile int sink = 0;
    for (int s = 0; s < n_seq; ++s) {
        int dep = 0;
        run_sequence_with(t_count, all_rows[s], use_old, dep);
        sink += dep;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    (void)sink;
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / n_seq;
}

// Wrappers so we can pass as function pointer
static std::vector<std::vector<uint64_t>> gen_sparse3(int t, unsigned s) {
    return generate_rows_sparse(t, 3, s);
}
static std::vector<std::vector<uint64_t>> gen_sparse5(int t, unsigned s) {
    return generate_rows_sparse(t, 5, s);
}

int main() {
    printf("Direct nullspace micro-benchmark\n");
    printf("'old' = column scan + back-substitution\n");
    printf("'new' = first_set_bit scan + no back-sub\n\n");

    struct Case { int t; int n_seq; };
    Case cases[] = {
        { 5,  20000},
        {10,  10000},
        {20,   5000},
        {30,   2000},
        {50,   1000},
        {75,    500},
        {100,   200},
        {150,    80},
        {200,    40},
    };

    // Warm up
    time_sequences(20, 500, false, generate_rows_dense);
    time_sequences(20, 500, true,  generate_rows_dense);

    for (int pass = 0; pass < 3; ++pass) {
        RowGen gen;
        const char* label;
        if (pass == 0) { gen = generate_rows_dense; label = "DENSE (50% bits set)"; }
        if (pass == 1) { gen = gen_sparse3;          label = "SPARSE weight=3 (real-circuit-like)"; }
        if (pass == 2) { gen = gen_sparse5;          label = "SPARSE weight=5"; }

        printf("--- %s ---\n", label);
        printf("%-8s  %12s  %12s  %8s\n",
               "t_count", "old(us/seq)", "new(us/seq)", "speedup");
        for (auto& c : cases) {
            double t_old = time_sequences(c.t, c.n_seq, true,  gen);
            double t_new = time_sequences(c.t, c.n_seq, false, gen);
            printf("%-8d  %12.2f  %12.2f  %8.2fx\n",
                   c.t, t_old, t_new, t_old / t_new);
            fflush(stdout);
        }
        printf("\n");
    }
    return 0;
}
