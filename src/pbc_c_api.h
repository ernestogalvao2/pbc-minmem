/* pbc_c_api.h — Minimal zero-dependency C ABI for PBC-MinMem.
 *
 * All functions return a heap-allocated JSON string on success (free with
 * pbc_free_string) or NULL on error (if err_out != NULL, receives a
 * heap-allocated error message also freed with pbc_free_string).
 *
 * Thread safety: calls into pbc_run_task1_qasm_json and
 * pbc_run_task2_cap_qasm_json are serialized internally via a process-wide
 * mutex so concurrent callers cannot race on process-wide compiler defaults.
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PbcTask1Options {
    int32_t shots;               /* default: 1024 */
    int32_t group_mode;          /* 0=none, 1=merge, 2=free-groups, 3=two-sided, 4=reorder */
    int32_t complete_readouts;   /* 0=off, 1=z, 2=xyz, 3=joint */
    int32_t min_area;            /* 0/1: with group_mode==4, break peak ties by area */
    int32_t pivot_policy;        /* 0=newest (LIFO), 1=oldest (FIFO), 2=deadline, 3=weighted, 4=lookahead, 5=hw-aware */
    uint32_t seed;               /* default: 0 (random) */
    int32_t threads;             /* default: 1 */
    int32_t rus_cap;             /* default: 20 (1..52) */
    int32_t dummy;               /* 0/1 */
    int32_t use_mbqc;            /* 0/1 (default: 1) */
    int32_t reference_backend;   /* 0/1 */
    int32_t null_backend;        /* 0/1 */
    int32_t profile_latency;     /* 0/1 */
    int32_t hw_report;           /* 0/1 (implies profile_latency; preserves reference_backend unless null_backend is set) */
} PbcTask1Options;

typedef struct PbcTask2CapOptions {
    int32_t cap;                   /* live magic-qubit cap >= 0 */
    int32_t adaptive;              /* 0/1 */
    int32_t use_bennett;           /* 0/1 */
    int32_t opt_sampling;          /* 0/1 */
    int32_t lower_physical_blocks; /* 0/1 (default: 1) */
    int32_t partial_reduce_blocks; /* 0/1 (default: 1) */
    int32_t pivot_policy;          /* 0=newest (LIFO), 1=oldest (FIFO), 2=deadline, 3=weighted, 4=lookahead, 5=hw-aware */
    double precision;              /* default: 0.05 */
    double confidence;             /* default: 0.99 */
    uint32_t seed;                 /* default: 0 (random) */
    int32_t threads;               /* default: 1 */
    int32_t rus_cap;               /* default: 20 */
    int32_t reference_backend;     /* 0/1 */
    int32_t null_backend;          /* 0/1 */
    int32_t profile_latency;       /* 0/1 */
    int32_t hw_report;             /* 0/1 */
} PbcTask2CapOptions;

const char* pbc_version(void);

PbcTask1Options pbc_default_task1_options(void);
PbcTask2CapOptions pbc_default_task2_cap_options(void);

char* pbc_run_task1_qasm_json(const char* qasm_text,
                              const PbcTask1Options* opts,
                              char** err_out);

char* pbc_run_task2_cap_qasm_json(const char* qasm_text,
                                  const PbcTask2CapOptions* opts,
                                  char** err_out);

void pbc_free_string(char* s);

#ifdef __cplusplus
}
#endif
