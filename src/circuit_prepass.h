// circuit_prepass.h — General-purpose cost-guarded pre-compilation portfolio for PBC-MinMem.
//
// Two orthogonal, sound, zero-hint circuit passes + automatic heuristic/cost-guarded selection:
//   1. Clean-Ancilla SSA (Static Single Assignment):
//      Tracks unread clean ancilla wires via exact symbolic ANF polynomials (with an opaque
//      product cache for matched CCX compute/uncompute pairs) and splits wires onto fresh
//      indices whenever they provably return to |0>. Unlocks measurement-based uncomputation
//      (--free-groups) on every intermediate subroutine/iteration (Grover, Shor, Phase-Gradient
//      AQFT, reversible arithmetic) with zero extra live qubits. Supports both fine (all |0>
//      returns) and coarse (subroutine/iteration-boundary) splitting granularities.
//   2. Iterated Pauli-Frame Subspace Pre-Closure (4.1) + Z_8 Phase-Polynomial Re-Synthesis (4.2):
//      Operates in the exact rotation frame with Hermitian Y-phase tracking:
//        - 4.1: Canonicalizes block axes modulo ker_{F_2}(X_{<= i}) of initial |0>^n stabilizers
//               and collapses trivial/canceling commuting T/CS/CCZ blocks.
//        - 4.2A: Cubic-radical GL(d, F_2) basis compression factoring out ker(c_{ijk}).
//        - 4.2B: Collective-parity clique & complete-multipartite factorization of quadratic CS.
//        - 4.2C: Exact Heyfron-Campbell TODD (Third-Order Duplicate & Destroy) over F_2.
//      Preserves pure Clifford+T basis on T-only inputs (never silently introduces CS/CCZ).
//   3. Portfolio Driver (`run_prepass_and_free_group_pass`):
//      Uses fast structural heuristics + sequential cost-guarded trials against baseline
//      `free_group_pass` to pick the best valid candidate with strict no-regression guarantees.

#pragma once

#include "rot_reduce.h"

#include <string>
#include <vector>

enum class PrepassMode {
    Off = 0,     // Disable pre-passes (legacy behavior)
    Auto = 1,    // Heuristic + cost-guarded sequential portfolio (default when group_mode >= 2)
    Ssa = 2,     // Cost-guarded Clean-Ancilla SSA only
    Resynth = 3, // Cost-guarded Pauli-frame 4.1 + 4.2 re-synthesis only
    Full = 4     // Force-try all candidates (SSA fine/coarse, Resynth, SSA+Resynth) with cost-guard
};

const char* prepass_mode_name(PrepassMode m);
PrepassMode parse_prepass_mode(const std::string& s);

// Process-wide default prepass mode (mirrors QuCirc::group_mode_default()).
PrepassMode& prepass_mode_default();

struct PrepassStats {
    int ran = 0;                       // 1 if prepass portfolio executed
    std::string mode = "off";          // requested mode: off|auto|ssa|resynth|full
    std::string winner = "baseline";   // selected strategy: baseline|ssa|ssa_coarse|resynth|resynth+ssa|ssa+resynth
    int q_in = 0, q_out = 0;           // data qubit count before / after selected prepass (excl. c_aux)
    int ssa_splits = 0;                // clean-|0> splits performed in winning candidate (0 if none)
    int resynth_iters = 0;             // iterated 4.1+4.2 passes performed in winning candidate
    int resynth_subspace_subs = 0;     // S_init-subspace canonicalizations in winning candidate
    int resynth_radical_clusters = 0;  // clusters compressed by 4.2A cubic radical
    int resynth_clique_clusters = 0;   // clusters compressed by 4.2B collective parity
    int resynth_todd_clusters = 0;     // clusters compressed by 4.2C TODD
    int candidates_tried = 0;          // number of non-baseline candidates evaluated
    double prepass_ms = 0.0;           // wall time spent in prepass candidate generation & checks
};

struct SsaResult {
    bool modified = false;
    int orig_wires = 0;
    int new_wires = 0;
    int splits = 0;
    int cand_anc = 0;
};

struct ResynthResult {
    bool modified = false;
    bool pure_clifford = false;
    int iters = 0;
    int magic_in = 0;
    int magic_out = 0;
    int subspace_subs = 0;
    int radical_clusters = 0;
    int clique_clusters = 0;
    int todd_clusters = 0;
};

// Standalone Clean-Ancilla SSA pass on canonical q_stab/c_stab circuit_list.
// coarse=false splits every provable |0> return; coarse=true splits only across subroutine/iteration
// boundaries (where a non-diagonal gate touched a control/non-target wire since the last compute).
SsaResult apply_clean_ancilla_ssa(std::vector<std::string>& lines,
                                  int& q_count,
                                  bool coarse = false,
                                  int max_new_wires = 1024);

// Standalone Iterated Pauli-Frame Subspace Pre-Closure (4.1) + Z_8 Phase-Polynomial Re-Synthesis (4.2)
// on canonical q_stab/c_stab circuit_list.
// allow_multi_qubit_magic: if false (pure Clifford+T input), only emits Clifford+T reductions
// (never introduces native CS/CCZ gates).
ResynthResult apply_pauli_frame_resynth(std::vector<std::string>& lines,
                                        int q_count,
                                        bool allow_multi_qubit_magic = true,
                                        bool enable_todd = true,
                                        int max_iters = 8);

// Unified cost-guarded portfolio driver wrapping `free_group_pass` for group_mode >= 1.
// Updates `lines` and `q_count` (including any SSA wires, NOT including gstats.n_aux which caller adds),
// returns `GroupPassStats` of the winning candidate, and populates `pstats` and optional `schedule_out`.
GroupPassStats run_prepass_and_free_group_pass(std::vector<std::string>& lines,
                                               int& q_count,
                                               int group_mode,
                                               const RotReduceConfig& rcfg,
                                               PrepassMode prepass_mode,
                                               PrepassStats* pstats = nullptr,
                                               CompiledSchedule* schedule_out = nullptr);

// Legacy overload forwarding through RotReduceConfig::from_globals().
GroupPassStats run_prepass_and_free_group_pass(std::vector<std::string>& lines,
                                               int& q_count,
                                               int group_mode,
                                               int complete_mode,
                                               bool no_t_merge,
                                               PrepassMode prepass_mode,
                                               PrepassStats* pstats = nullptr);
