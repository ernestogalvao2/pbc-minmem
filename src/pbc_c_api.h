/* pbc_c_api.h — Zero-dependency C ABI for PBC-MinMem.
 *
 * All JSON-returning functions return a heap-allocated UTF-8 JSON string on
 * success (free with pbc_free_string) or NULL on error (if err_out != NULL,
 * receives a heap-allocated error message also freed with pbc_free_string).
 *
 * ABI versioning: every options/callbacks struct starts with `uint32_t struct_size`.
 * Always initialize option structs via `pbc_default_*()` so `struct_size` and
 * all trailing defaults are populated cleanly.
 *
 * Thread safety: all Task 1, compile-once/run-many, and Task 2 C ABI calls use
 * per-call CompileConfig / ExecConfig state with zero mutation of process-wide
 * globals, so independent calls execute concurrently without a global lock.
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PBC_C_API_ABI_VERSION 1u

typedef struct PbcTask1Options {
    uint32_t struct_size;        /* must equal sizeof(PbcTask1Options) */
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

    /* v1.0 feature-parity extensions */
    int32_t prepass_mode;        /* -1=auto-by-group-mode, 0=off, 1=auto, 2=ssa, 3=resynth, 4=full */
    int32_t reorder_opt;         /* 0=width, 1=area, 2=max-age, 3=cx, 4=feedback-depth */
    int32_t target_width;        /* -1=unconstrained, >=0 width budget */
    int32_t reorder_exact_k;     /* 0=off (default), 1..20=exact bitmask DP when K <= N */
    int32_t group_rank_cap;      /* 1..63 (default: 63) */
    int32_t readout_only_m1;     /* 0/1: opt-in m=1 readout-only exact/JIT compiler */
    int32_t sim_direct_rz;       /* 0/1: direct classical rotation injection (no RUS) */
    int32_t sv_fp32;             /* 0/1: FP32 CPU statevector (up to 30 live qubits) */
    int32_t capture_schedule;    /* 0/1: include compiled schedule IR ("schedule") in output JSON */
    double ctrl_step_us;         /* <=0: auto (measured p50); >0: override controller step time (us) in hw_report */
    int32_t noisy_backend;       /* 0/1: run NoisyLiveBackend (requires threads==1, dummy==0) */
    double p1_depol;             /* 1q depolarizing error rate when noisy_backend != 0 (<0 -> profile/preset default) */
    double p2_depol;             /* 2q depolarizing error rate when noisy_backend != 0 (<0 -> profile/preset default) */
    double p_meas;               /* measurement flip rate when noisy_backend != 0 (<0 -> profile/preset default) */
    const char* target_arch;     /* NULL or "ion-qccd"|"neutral-atom"|"sc-heavyhex"|"ftqc-lattice" */
    const char* hw_profile_path; /* NULL or path to JSON hardware profile */
    int32_t batch_readout;       /* 0=off (default), 1=strict, 2=dag */
} PbcTask1Options;

typedef struct PbcTask2CapOptions {
    uint32_t struct_size;          /* must equal sizeof(PbcTask2CapOptions) */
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

    /* v1.0 feature-parity extensions */
    int32_t readout_only_m1;       /* 0/1: opt-in m=1 readout-only exact/JIT planner */
    int32_t ro_force_sample;       /* 0/1: force sampling even when exact Fourier mean succeeds */
    int32_t max_v;                 /* default: 16 (1..48) */
    int32_t max_leaves;            /* default: 4096 (1..262144) */
    double ctrl_step_us;           /* <=0: auto (measured p50); >0: override controller step time (us) */
    const char* target_arch;       /* NULL or preset name */
    const char* hw_profile_path;   /* NULL or path to JSON hardware profile */
} PbcTask2CapOptions;

/* C callback interface for custom LiveBackend implementations (QPU controllers,
 * tensor-network simulators, GPU/MPI backends, Python/Rust/Julia bindings). */
typedef struct PbcMagicBlock {
    int32_t kind;   /* 0=T, 1=Tdg, 2=CS, 3=CSdg, 4=CCZ, 5=Rot */
    int32_t first;  /* compact live slot index where block is appended */
    int32_t size;   /* number of magic qubits in this block (1, 2, or 3) */
    double angle;   /* radians (used when kind == 5) */
} PbcMagicBlock;

typedef struct PbcLiveRead {
    int32_t width;          /* current live register width before release */
    int32_t pivot;          /* compact slot index to measure and release */
    uint64_t h;             /* bitmask of slots receiving H */
    uint64_t sh;            /* bitmask of slots receiving S then H */
    uint64_t controls;      /* bitmask of CX control slots targeting pivot */
    double uniform;         /* optional seeded uniform draw in [0, 1) for simulators */
    int32_t reverse_draw;   /* simulator hint for seeded trajectory matching */
    int32_t gates_feedback; /* 1 if this outcome gates an explicit conditional Clifford */
    int32_t causal_depth;   /* causal depth along conditional-Clifford chains */
} PbcLiveRead;

typedef struct PbcLiveBackendCallbacks {
    uint32_t struct_size;     /* must equal sizeof(PbcLiveBackendCallbacks) */
    int32_t max_live_qubits;  /* <=0 defaults to 26; capped at 63 */
    void* user_data;
    void (*begin_shot)(void* user_data);
    void (*prepare)(void* user_data, const PbcMagicBlock* block);
    int32_t (*measure_release)(void* user_data, const PbcLiveRead* read);
    /* Optional (NULL -> built-in pivot selection): return slot index in live_sup or -1 */
    int32_t (*choose_pivot)(void* user_data, uint64_t live_sup,
                            const int32_t* slot_ages, int32_t width);
    void (*end_shot)(void* user_data);
} PbcLiveBackendCallbacks;

/* Opaque handle for compile-once / run-many Task 1 execution. */
typedef struct PbcCompiledCircuit PbcCompiledCircuit;

const char* pbc_version(void);
uint32_t pbc_abi_version(void);

PbcTask1Options pbc_default_task1_options(void);
PbcTask2CapOptions pbc_default_task2_cap_options(void);
PbcLiveBackendCallbacks pbc_default_live_backend_callbacks(void);

char* pbc_run_task1_qasm_json(const char* qasm_text,
                              const PbcTask1Options* opts,
                              char** err_out);

char* pbc_run_task1_with_backend_json(const char* qasm_text,
                                      const PbcTask1Options* opts,
                                      const PbcLiveBackendCallbacks* backend,
                                      char** err_out);

char* pbc_run_task2_cap_qasm_json(const char* qasm_text,
                                  const PbcTask2CapOptions* opts,
                                  char** err_out);

char* pbc_run_task2_cap_with_backend_json(const char* qasm_text,
                                          const PbcTask2CapOptions* opts,
                                          const PbcLiveBackendCallbacks* backend,
                                          char** err_out);

/* Compile-once / run-many Task 1 API (thread-safe: one handle may be shared
 * read-only across concurrent pbc_run_compiled_task1_json calls). */
PbcCompiledCircuit* pbc_compile_qasm(const char* qasm_text,
                                     const PbcTask1Options* opts,
                                     char** err_out);

char* pbc_compiled_schedule_json(const PbcCompiledCircuit* compiled,
                                 char** err_out);

char* pbc_run_compiled_task1_json(const PbcCompiledCircuit* compiled,
                                  const PbcTask1Options* run_opts,
                                  const PbcLiveBackendCallbacks* backend,
                                  char** err_out);

void pbc_free_compiled(PbcCompiledCircuit* compiled);

void pbc_free_string(char* s);

#ifdef __cplusplus
}
#endif
