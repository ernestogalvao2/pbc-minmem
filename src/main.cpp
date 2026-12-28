#include "hw_profile.h"
#include "hw_report.h"
#include "noisy_backend.h"
#include "profiling_backend.h"
#include "reference_backend.h"
#include "routed_backend.h"
// main.cpp — CLI entry point for PBC-MinMem (adaptive Pauli-based computation).
//
// Usage:
//   pbc --task1 <dir> <circuit> [options]
//   pbc --task1 <circuit.qasm> [options]
//   pbc --task2 <dir> <circuit> [options]
//   pbc --task2 <circuit.qasm> [options]
//
// Builds on CompHybPBC (Peres & Galvao, Quantum 7, 1126 (2023)).

#include "circuit_prepass.h"
#include "graph_pbc.h"
#include "hybrid_cap.h"
#include "nf_tree.h"
#include "pbc_compiler.h"
#include "readout_only_m1.h"
#include "rot_reduce.h"

#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#define PBC_MINMEM_VERSION "1.0.0"

namespace {
struct ScopedScratchDir {
    std::filesystem::path path;
    bool active = false;
    std::filesystem::path create() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "pbc_minmem_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* made = ::mkdtemp(buf.data());
        if (!made) throw std::runtime_error("failed to create temporary scratch directory via mkdtemp");
        path = made;
        active = true;
        return path;
    }
    ~ScopedScratchDir() noexcept {
        if (active) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

const char* require_value(int& i, int argc, char* argv[], const char* flag) {
    if (i + 1 >= argc)
        throw std::invalid_argument(std::string("option '") + flag + "' requires a value");
    return argv[++i];
}

int parse_int_arg(const char* raw, const char* flag) {
    const size_t len = std::strlen(raw);
    if (len == 0)
        throw std::invalid_argument(std::string("invalid integer for ") + flag + ": ''");
    int v = 0;
    const auto res = std::from_chars(raw, raw + len, v);
    if (res.ec != std::errc{} || res.ptr != raw + len)
        throw std::invalid_argument(std::string("invalid integer for ") + flag + ": '" + raw + "'");
    return v;
}

unsigned parse_uint_arg(const char* raw, const char* flag) {
    const size_t len = std::strlen(raw);
    if (len == 0 || raw[0] == '-')
        throw std::invalid_argument(std::string("invalid non-negative integer for ") + flag + ": '" + raw + "'");
    unsigned long long v = 0;
    const auto res = std::from_chars(raw, raw + len, v);
    if (res.ec != std::errc{} || res.ptr != raw + len || v > std::numeric_limits<unsigned>::max())
        throw std::invalid_argument(std::string("invalid unsigned 32-bit integer for ") + flag + ": '" + raw + "'");
    return static_cast<unsigned>(v);
}

double parse_double_arg(const char* raw, const char* flag) {
    if (!raw || *raw == '\0')
        throw std::invalid_argument(std::string("invalid number for ") + flag + ": ''");
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(raw, &end);
    if (errno == ERANGE || end != raw + std::strlen(raw) || !std::isfinite(v))
        throw std::invalid_argument(std::string("invalid finite number for ") + flag + ": '" + raw + "'");
    return v;
}

unsigned resolve_effective_seed(unsigned seed) {
    if (seed != 0) return seed;
    std::random_device rd;
    unsigned s = rd();
    return s == 0 ? 1u : s;
}
}  // namespace

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    static const char* HEX = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(HEX[(c >> 4) & 0xF]);
                    out.push_back(HEX[c & 0xF]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

static void print_usage(const char* prog, std::ostream& os = std::cerr) {
    os
        << "PBC-MinMem " PBC_MINMEM_VERSION " — Pauli-Based Computation compiler and simulator\n"
        << "  (builds on CompHybPBC: Peres & Galvao, Quantum 7, 1126 (2023))\n\n"
        << "Usage:\n"
        << "  " << prog << " --task1 <dir> <circuit> [options]\n"
        << "  " << prog << " --task1 <circuit.qasm> [options]    (auto scratch dir)\n"
        << "  " << prog << " --task2 <dir> <circuit> [options]\n"
        << "  " << prog << " --task2 <circuit.qasm> [options]    (auto scratch dir)\n"
        << "  " << prog << " --help | -h | --version\n\n"
        << "Arguments:\n"
        << "  <dir>           Directory containing the input .qasm file\n"
        << "  <circuit>       Name of the .qasm file (without extension)\n"
        << "  <circuit.qasm>  Path to a .qasm file (runs in a temp dir cleaned up on exit)\n\n"
        << "Conventions:\n"
        << "  Histogram keys list measurement outcomes left-to-right in measure-statement\n"
        << "  order (bit 0 = first measure line; reverse of Qiskit display order).\n\n"
        << "Task 1 options (PBC compilation + simulation):\n"
        << "  --shots N          Number of shots (default: 1024)\n"
        << "  --paths N          Paths to file / greedy paths (default: 0)\n"
        << "  --dummy            Use coin-flip instead of statevector sim\n"
        << "  --greedy-order N   Greedy optimizer order (default: -1 = off)\n"
        << "  --seed N           RNG seed (default: 0 = random)\n"
        << "  --threads N        Number of threads (default: 1)\n"
        << "  --mbqc             Use MBQC tableau pipeline (default in Task 1; accepted explicitly\n"
        << "                     for compatibility; optional in Task 2 --vq; Task 1 dispatches to\n"
        << "                     the t-independent O((q_count+b_max)^2) CompactTableau with dynamic\n"
        << "                     wide --dummy support beyond 64 live slots, falling back to\n"
        << "                     newest for weighted/lookahead/hw-aware above 64 live slots;\n"
        << "                     legacy PbcStateMbqc is kept for --greedy-order >= 0, --paths,\n"
        << "                     --sv-mode eager/lazy, and Task 2 --cap)\n"
        << "  --legacy-string    Use legacy string-tableau pipeline in Task 1 (pre-MBQC fallback)\n"
        << "  --o1               Use O1-order tableau pipeline + Theorem 1 weight recording\n"
        << "  --rus-cap K        Max rungs of a repeat-until-success ladder for rz/p/u1 with a\n"
        << "                     non-dyadic angle (1..52, default 20; --mbqc and --legacy-string)\n"
        << "  --allow-rus-failure\n"
        << "                     Exit 0 instead of 2 on physical runs when bounded RUS ladders\n"
        << "                     incur failures (Task 1) or eps_sys >= precision (Task 2)\n"
        << "  --sim-direct-rz    Opt-in classical simulation mode (Task 1 CompactTableau): inject\n"
        << "                     rz(theta), t, and tdg deterministically onto the compressed live\n"
        << "                     statevector without 20-rung RUS ladders (zero RUS error, -1 live\n"
        << "                     qubit on surface/QLDPC codes; supports native reset and per-shot\n"
        << "                     Pauli noise x_err/y_err/z_err/depol1/pauli_noise)\n"
        << "  --sv-fp32          Use single-precision std::complex<float> in CompactTableau's\n"
        << "                     compressed live statevector (2x less RAM, raises live cap to 30)\n"
        << "  --out-b8 FILE      Write Task 1 shot bitstrings in Stim-compatible bit-packed .b8\n"
        << "                     format (LSB-first per shot) for PyMatching / ldpc ingestion\n"
        << "  --free-gadgets     Delete free T/T\u2020 gadgets before compiling (output law unchanged);\n"
        << "                     Task 1 also reduces CS/CCZ blocks with a free qubit to Clifford +\n"
        << "                     Z measurement. No rotations (use --free-groups). Any Task 1\n"
        << "                     pipeline; Task 2: T/T\u2020 only, before virtual gadgets are chosen\n"
        << "  --merge-commuting  Merge T/T\u2020 gates whose rotation-frame axes are equal up to\n"
        << "                     sign, after moving each back past commuting gates (unitary;\n"
        << "                     Task 1, any pipeline)\n"
        << "  --free-groups      --merge-commuting, then reduce every group of commuting T/T\u2020\n"
        << "                     and every CS/CCZ block by its free subgroup: free parts measured\n"
        << "                     with auxiliary qubits, the rest restricted to the outcome\n"
        << "                     (classically controlled Clifford), all-free gates deleted;\n"
        << "                     iterated aux-free pre-closure also collapses commuting same-span\n"
        << "                     CS/CS\u2020/CCZ pairs up to diagonal Cliffords and merges commuting\n"
        << "                     same-axis rz/p/u1 rotations (snapping pi/4 multiples), deleting\n"
        << "                     free rotations. Output law unchanged. Task 1 only; supersedes\n"
        << "                     --free-gadgets\n"
        << "  --two-sided        --free-groups, then measure early every product of readouts\n"
        << "                     that commutes with all magic gates still to come (auxiliary\n"
        << "                     qubits). Output law unchanged. Task 1 only\n"
        << "  --reorder          --two-sided, after putting the magic gates in a new order\n"
        << "                     (only gates whose Paulis commute are exchanged) chosen to\n"
        << "                     lower the live magic register; does not raise predicted peak\n"
        << "                     without --target-width. Output law unchanged. Task 1 only\n"
        << "  --complete-readouts [off|z|xyz|joint]\n"
        << "                     Complete partial readouts (m < n) with a commuting stabilizer\n"
        << "                     basis on unread qubits AFTER free-group closure, for early\n"
        << "                     readouts and --reorder (bare flag = xyz; Task 1 default: off).\n"
        << "                     'joint' runs optimal joint completion (Theorem 3.2), achieving\n"
        << "                     floor((t+m)/3)+1 (and floor((g+m)/3)+b_max for blocks). Default\n"
        << "                     for Task 2 --cap ('joint' or 'z' supported under --cap).\n"
        << "  --group-rank-cap K Largest rank of a group of commuting T gates for the four\n"
        << "                     flags above (default 63, 1..63)\n"
        << "  --prepass M        Cost-guarded pre-compilation portfolio: auto (default with\n"
        << "                     --free-groups/--two-sided/--reorder), off, ssa (clean-ancilla\n"
        << "                     SSA), resynth (Pauli-frame subspace pre-closure + Z_8 phase-poly\n"
        << "                     re-synthesis: cubic-radical, collective-parity, TODD), or full\n"
        << "                     (Task 1 only; strict no-regression cost guard)\n"
        << "  --readout-only-m1  Opt-in single-readout (m=1) readout-only compiler and exact\n"
        << "                     sampler: d_X spectator compression, c_aux-faithful L1c/L2_fast,\n"
        << "                     peeled sparse adjoint Fourier (dyadic stoch_k0 / mix2 /\n"
        << "                     SWITCH+TRI block_mix2 / shallow adapt_block2), and JIT\n"
        << "                     pair-contraction fallback (Task 1 & Task 2 --cap Clifford+T,\n"
        << "                     m=1 only; falls back cleanly when ineligible or unimproved)\n"
        << "  --ro-max-states N  State cap for --readout-only-m1 L2/Fourier passes\n"
        << "                     (default 200000, 1000..10000000)\n"
        << "  --ro-force-sample  In Task 2 --cap --readout-only-m1, bypass the zero-shot\n"
        << "                     exact Fourier analytic mean and run the RO quantum/tree\n"
        << "                     sampler instead (for benchmarking quantum execution)\n"
        << "  --nf-tree          Write the normal-form PBC tree (reference branch, types,\n"
        << "                     branchers, adaptive layers) to <dir>/output/NF_tree.txt\n"
        << "  --sv-mode M        Statevector representation of the magic register (Task 1 --mbqc\n"
        << "                     and --legacy-string): auto (= compressed, exponential in peak live width)\n"
        << "                     eager (2^t, <=26 total), lazy, compressed\n"
        << "  --msi-name NAME    MSI output file name (default: MSI)\n"
        << "  --output-name NAME Output file name (default: Compilation_data)\n"
        << "  --resources-name N Resources file name (default: Resources_data)\n\n"
        << "Task 2 options (hybrid PBC):\n"
        << "  --vq N             Number of virtual gadgets, first in circuit order\n"
        << "                     (= virtual qubits for Clifford+T input; no rz/p/u1)\n"
        << "  --max-magic M      Instead: virtualize the gadgets that leave <= M physical\n"
        << "                     magic qubits with the fewest samples (exact minimum; no rz/p/u1)\n"
        << "  --cap C            [cap] Instead: virtualize T/T\u2020, rz(theta), CS/CS\u2020, CCZ/CCX gadgets\n"
        << "                     until EVERY sample's live magic register is <= C (gate-level\n"
        << "                     sampling; every sample is compiled in the order the selection assumed)\n"
        << "  --adaptive         [cap] Use adaptive decision-tree virtualization\n"
        << "                     (Bernstein/Bennett or binomial with --opt-sampling; falls back to static if no fewer samples)\n"
        << "  --bennett          [cap --adaptive] Tighten Bernstein to Bennett inequality\n"
        << "  --opt-sampling     [cap] Optimal subtree-l1 importance sampling (Lambda^2 <= E[W^2]) + Zubkov-Serov Binomial bound\n"
        << "  --hw-virt          [cap] Enable hardware-aware virtualization cost J(V) (default weights: w-cx=0.15, w-age=0.10, w-fb=0.25, w-var=1.0)\n"
        << "  --w-cx F           [cap] Routing/CX cost weight in J(V) (default with --hw-virt: 0.15)\n"
        << "  --w-age F          [cap] Age/T2 risk weight in J(V) (default with --hw-virt: 0.10)\n"
        << "  --w-fb F           [cap] Feedback DAG depth weight in J(V) (default with --hw-virt: 0.25)\n"
        << "  --w-var F          [cap] Variance log(l1^2) weight in J(V) (default: 1.0)\n"
        << "  --over-cap K       [cap] Allow up to K noise-driven virtualizations when reg_base <= cap\n"
        << "  --over-cap-l1 F    [cap] Max L1 multiplier for --over-cap (>= 1.0, default: 2.5)\n"
        << "  --max-v N          [cap] Max virtualized gates / tree depth (1..48, default: 16)\n"
        << "  --max-leaves N     [cap] Max adaptive tree leaves (1..262144, default: 4096)\n"
        << "  --observables FILE [cap] Batch multi-observable Task 2 (QWC grouping + per-group shared shots)\n"
        << "  --no-lower-blocks  [cap] Keep unvirtualized CS/CCZ blocks monolithic instead of\n"
        << "                     lowering them to diagonal 3-T/7-T when that lowers live register\n"
        << "  --no-partial-reduce [cap] Disable partial free-subgroup reduction of CS/CCZ blocks\n"
        << "  --precision F      Maximum additive probability error (epsilon in (0,1); default: 0.01)\n"
        << "  --confidence F     Confidence level in (0,1) (default: 0.99)\n"
        << "  --greedy-order N   Greedy optimizer order (default: -1 = off)\n"
        << "  --seed N           RNG seed (default: 0 = random)\n"
        << "  --threads N        Number of threads (default: 1)\n"
        << "  --msi-name NAME    MSI output file name (default: MSI)\n"
        << "  --resources-name N Resources file name (default: Resources_data)\n\n"
        << "Controller, lifetime, and profiling options (default Task 1 or Task 2 --cap):\n"
        << "  --reference-backend      Gate-by-gate CPU adapter + counters (1 thread, compressed)\n"
        << "  --null-backend           No-statevector controller adapter (coin-flip bits, <=63 live)\n"
        << "  --noisy-backend          Modular Monte Carlo Pauli/Kraus noisy LiveBackend (<=26 live)\n"
        << "  --noise-preset P         Noise preset: helios|sc|ion|none (default: from profile or helios)\n"
        << "  --noise-only C           Isolate channel: all|2q|mcmr|t2\n"
        << "  --eps-1q F               Override 1q depolarizing probability\n"
        << "  --eps-2q F               Override 2q depolarizing probability\n"
        << "  --eps-ro F               Override MCMR readout bit-flip probability\n"
        << "  --t1-us F                Override idle T1 relaxation time in us (0 = infinite)\n"
        << "  --t2-us F                Override idle T2 coherence time in us (0 = infinite)\n"
        << "  --idle-scale F           Multiply idle step duration (for ZNE scaling, default: 1.0)\n"
        << "  --blast-radius           Profile per-read feedback blast radius (Task 1 --mbqc only)\n"
        << "  --mitigate M             PBC-native mitigation: none|rem|protect-k|zne|pec (Task 1 --mbqc only)\n"
        << "  --protect-k K            Top-K feedback reads for --mitigate protect-k (default: 3)\n"
        << "  --profile-latency        Measure offline compile, inter-step classical latency, and qubit lifetimes\n"
        << "  --hw-report              Print/emit 5-platform timing & MaxAge/T2 scorecard (single pass)\n"
        << "  --ctrl-step-us F         Pin per-read classical controller step (us, >= 0) for deterministic\n"
        << "                           --hw-report / routed reports (default: measured p50, or 0 if no inter-step waits)\n"
        << "  --pivot-policy P         Pivot qubit retirement: newest|lifo (default), oldest|fifo,\n"
        << "                           deadline, weighted, lookahead, or hw-aware\n"
        << "  --batch-readout [M]      Parallel commuting-batch readout (Task 1 --mbqc): off (default),\n"
        << "                           strict (in-order), or dag (bounded-window wave batching; bare flag = dag).\n"
        << "                           Caps live width at sequential W_peak unless --target-width W is set\n"
        << "  --max-age K              Age threshold for --pivot-policy deadline (0 = unlimited)\n"
        << "  --age-weight L           Age weight lambda for --pivot-policy weighted (default: 1.0)\n"
        << "  --horizon H              Lookahead horizon 1..3 for --pivot-policy lookahead (default: 2)\n"
        << "  --hw-profile FILE        Load declarative device topology/calibration JSON profile\n"
        << "  --target-arch ARCH       Preset profile & defaults: ion-qccd|neutral-atom|sc-heavyhex|ftqc-lattice\n"
        << "  --target-width W         With --task1 --reorder, allow peak live register up to W\n"
        << "  --opt OBJ                With --task1 --reorder: width|area|max-age|cx|feedback-depth\n"
        << "  --min-area               With --reorder, accept equal-peak orders with smaller qubit-step area\n"
        << "  --reorder-exact-k N      With --reorder, run exact bitmask DP when post-reduction K <= N (0..20, default: 0)\n"
        << "  --export-schedule FILE   Write compiled adaptive PBC schedule IR (schema v1 JSON) to FILE\n"
        << "  --trace-shot FILE        Write shot-0 prepare/measure_release stream as JSONL\n"
        << "  --json FILE              Write structured JSON summary to FILE ('-' for stdout; logs go to stderr)\n"
        << "  --scratch                Copy input into an auto-cleaned temporary working directory\n"
        << "  --work-dir DIR           Copy input into DIR and write intermediate files there\n\n"
        << "Examples:\n"
        << "  " << prog << " --task1 examples/five_t.qasm --reorder --shots 2048\n"
        << "  " << prog << " --task2 tests/cap/e2e_ising6x3.qasm --cap 2 --adaptive --opt-sampling\n";
}

static bool match(const char* arg, const char* flag) {
    return std::strcmp(arg, flag) == 0;
}

int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; ++i) {
        if (match(argv[i], "--help") || match(argv[i], "-h")) {
            print_usage(argv[0], std::cout);
            return 0;
        }
        if (match(argv[i], "--version") || match(argv[i], "-V")) {
            std::cout << "PBC-MinMem " PBC_MINMEM_VERSION "\n";
            return 0;
        }
    }
    if (argc < 3) {
        print_usage(argv[0], std::cerr);
        return 1;
    }

    bool task1 = false;
    bool reference = false, null_backend = false, noisy_backend = false, profile_latency = false, vq_given = false;
    std::string noise_preset;
    std::string noise_only = "all";
    double ov_eps_1q = -1.0, ov_eps_2q = -1.0, ov_eps_ro = -1.0;
    double ov_t1_us = -1.0, ov_t2_us = -1.0, ov_idle_scale = 1.0;
    bool want_blast_radius = false;
    std::string mitigate_mode = "none";
    int protect_k = 3;
    bool hw_report = false;
    double ctrl_step_us_arg = 0.0;
    bool ctrl_step_us_set = false;
    std::string hw_profile_path;
    std::string target_arch;
    bool pivot_policy_set = false;
    bool max_age_set = false;
    bool age_weight_set = false;
    bool horizon_set = false;
    bool opt_set = false;
    bool lower_blocks_set = false;
    bool min_area = false;
    bool use_scratch = false;
    std::string work_dir_arg;
    PivotPolicy pivot_policy = PivotPolicy::Newest;
    BatchReadoutMode batch_readout = BatchReadoutMode::Off;
    int pivot_max_age = 0;
    double pivot_age_weight = 1.0;
    int pivot_horizon = 2;
    int target_width = -1;
    ReorderOpt reorder_opt = ReorderOpt::Width;
    int reorder_exact_k = 0;
    std::string export_schedule_path;
    std::string trace_shot_path;
    std::string json_out_path;
    ReferenceBackend ref_adapter;
    NullBackend null_adapter;
    std::unique_ptr<NoisyLiveBackend> noisy_adapter;
    std::unique_ptr<RoutedLiveBackend> routed_adapter;
    std::unique_ptr<ProfilingBackend> prof_adapter;
    std::unique_ptr<HwReportBackend> hw_adapter;
    std::string orig_input_path;
    std::string dir, circuit;
    int shots = 1024;
    int paths_to_file = 0;
    bool dummy = false;
    int greedy_order = -1;
    unsigned seed = 0;
    int num_threads = 1;
    int virtual_qubits = 1;
    int max_magic = -1;
    int cap_live = -1;
    bool cap_adaptive = false;
    bool cap_bennett = false;
    bool cap_opt_sampling = false;
    bool cap_hw_virt = false;
    double cap_w_cx = 0.0, cap_w_age = 0.0, cap_w_fb = 0.0, cap_w_var = 1.0;
    bool cap_w_cx_set = false, cap_w_age_set = false, cap_w_fb_set = false;
    int cap_over_cap = 0;
    double cap_over_cap_l1 = 2.5;
    int cap_max_v = 16;
    int cap_max_leaves = 4096;
    std::string cap_observables_path;
    double precision = 0.01;
    double confidence_level = 0.99;
    std::string msi_name = "MSI";
    std::string output_name = "Compilation_data";
    std::string resources_name = "Resources_data";
    int rus_cap = 20;
    bool allow_rus_failure = false;
    bool sim_direct_rz = false;
    bool sv_fp32 = false;
    std::string out_b8_path;
    SvMode sv_mode = SvMode::Auto;
    bool use_mbqc = false;
    bool use_mbqc_set = false;
    bool use_legacy_string = false;
    bool free_gadgets = false;
    bool nf_tree = false;
    int group_mode = 0;
    PrepassMode prepass_mode = PrepassMode::Auto;
    bool prepass_mode_set = false;
    int complete_readouts = 0;
    bool complete_readouts_set = false;
    bool cap_lower_blocks = true;
    bool cap_partial_reduce = true;
    int rank_cap = -1;
    bool use_o1 = false;
    bool readout_only_m1 = false;
    int ro_max_states = 200000;
    bool ro_max_states_set = false;
    bool ro_force_sample = false;

    // Parse task flag
    if (match(argv[1], "--task1")) {
        task1 = true;
    } else if (match(argv[1], "--task2")) {
        // task1 stays false -> task2 path
    } else {
        std::cerr << "Error: first argument must be --task1 or --task2\n\n";
        print_usage(argv[0], std::cerr);
        return 1;
    }

    int opt_start = 4;
    const bool single_file_mode = ends_with(argv[2], ".qasm");
    if (single_file_mode) {
        std::filesystem::path p(argv[2]);
        orig_input_path = p.string();
        dir = p.parent_path().empty() ? "./" : (p.parent_path().string() + "/");
        circuit = p.stem().string();
        use_scratch = true;   // single-file mode never pollutes the input directory
        opt_start = 3;
    } else {
        if (argc < 4) {
            print_usage(argv[0], std::cerr);
            return 1;
        }
        dir = argv[2];
        circuit = argv[3];
        if (!dir.empty() && dir.back() != '/') dir += '/';
        orig_input_path = dir + circuit + ".qasm";
    }

    ScopedScratchDir scratch_guard;
    try {
        // Parse optional flags with strict validation.
        for (int i = opt_start; i < argc; ++i) {
            if (match(argv[i], "--precompile") || match(argv[i], "--h-gadget") || match(argv[i], "--lc")) {
                throw std::invalid_argument(
                    std::string(argv[i]) +
                    " is not supported on the public CLI "
                    "(use --mbqc or the default pipeline)");
            } else if (match(argv[i], "--reference-backend")) {
                reference = true;
            } else if (match(argv[i], "--null-backend")) {
                null_backend = true;
            } else if (match(argv[i], "--noisy-backend")) {
                noisy_backend = true;
            } else if (match(argv[i], "--noise-preset")) {
                noise_preset = require_value(i, argc, argv, "--noise-preset");
            } else if (match(argv[i], "--noise-only")) {
                noise_only = require_value(i, argc, argv, "--noise-only");
            } else if (match(argv[i], "--eps-1q")) {
                ov_eps_1q = parse_double_arg(require_value(i, argc, argv, "--eps-1q"), "--eps-1q");
            } else if (match(argv[i], "--eps-2q")) {
                ov_eps_2q = parse_double_arg(require_value(i, argc, argv, "--eps-2q"), "--eps-2q");
            } else if (match(argv[i], "--eps-ro")) {
                ov_eps_ro = parse_double_arg(require_value(i, argc, argv, "--eps-ro"), "--eps-ro");
            } else if (match(argv[i], "--t1-us")) {
                ov_t1_us = parse_double_arg(require_value(i, argc, argv, "--t1-us"), "--t1-us");
            } else if (match(argv[i], "--t2-us")) {
                ov_t2_us = parse_double_arg(require_value(i, argc, argv, "--t2-us"), "--t2-us");
            } else if (match(argv[i], "--idle-scale")) {
                ov_idle_scale = parse_double_arg(require_value(i, argc, argv, "--idle-scale"), "--idle-scale");
            } else if (match(argv[i], "--blast-radius")) {
                want_blast_radius = true;
            } else if (match(argv[i], "--mitigate")) {
                mitigate_mode = require_value(i, argc, argv, "--mitigate");
            } else if (match(argv[i], "--protect-k")) {
                protect_k = parse_int_arg(require_value(i, argc, argv, "--protect-k"), "--protect-k");
            } else if (match(argv[i], "--profile-latency")) {
                profile_latency = true;
            } else if (match(argv[i], "--hw-report")) {
                hw_report = true;
            } else if (match(argv[i], "--ctrl-step-us")) {
                ctrl_step_us_arg = parse_double_arg(require_value(i, argc, argv, "--ctrl-step-us"), "--ctrl-step-us");
                if (!std::isfinite(ctrl_step_us_arg) || ctrl_step_us_arg < 0.0)
                    throw std::invalid_argument("--ctrl-step-us must be finite and >= 0");
                ctrl_step_us_set = true;
            } else if (match(argv[i], "--hw-profile")) {
                hw_profile_path = require_value(i, argc, argv, "--hw-profile");
            } else if (match(argv[i], "--target-arch")) {
                target_arch = require_value(i, argc, argv, "--target-arch");
            } else if (match(argv[i], "--scratch")) {
                use_scratch = true;
            } else if (match(argv[i], "--work-dir")) {
                work_dir_arg = require_value(i, argc, argv, "--work-dir");
                use_scratch = false;
            } else if (match(argv[i], "--min-area")) {
                min_area = true;
            } else if (match(argv[i], "--pivot-policy")) {
                pivot_policy = parse_pivot_policy(require_value(i, argc, argv, "--pivot-policy"));
                pivot_policy_set = true;
            } else if (match(argv[i], "--batch-readout")) {
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    batch_readout = parse_batch_readout(argv[++i]);
                } else {
                    batch_readout = BatchReadoutMode::Dag;
                }
            } else if (match(argv[i], "--max-age")) {
                pivot_max_age = parse_int_arg(require_value(i, argc, argv, "--max-age"), "--max-age");
                max_age_set = true;
            } else if (match(argv[i], "--age-weight")) {
                pivot_age_weight = parse_double_arg(require_value(i, argc, argv, "--age-weight"), "--age-weight");
                age_weight_set = true;
            } else if (match(argv[i], "--horizon")) {
                pivot_horizon = parse_int_arg(require_value(i, argc, argv, "--horizon"), "--horizon");
                horizon_set = true;
            } else if (match(argv[i], "--target-width")) {
                target_width = parse_int_arg(require_value(i, argc, argv, "--target-width"), "--target-width");
                if (target_width < 0)
                    throw std::invalid_argument("--target-width must be >= 0");
            } else if (match(argv[i], "--opt")) {
                reorder_opt = parse_reorder_opt(require_value(i, argc, argv, "--opt"));
                opt_set = true;
            } else if (match(argv[i], "--reorder-exact-k")) {
                reorder_exact_k = parse_int_arg(require_value(i, argc, argv, "--reorder-exact-k"), "--reorder-exact-k");
                if (reorder_exact_k < 0 || reorder_exact_k > 20)
                    throw std::invalid_argument("--reorder-exact-k must be between 0 and 20");
            } else if (match(argv[i], "--export-schedule")) {
                export_schedule_path = require_value(i, argc, argv, "--export-schedule");
            } else if (match(argv[i], "--trace-shot")) {
                trace_shot_path = require_value(i, argc, argv, "--trace-shot");
            } else if (match(argv[i], "--json")) {
                json_out_path = require_value(i, argc, argv, "--json");
            } else if (match(argv[i], "--shots")) {
                shots = parse_int_arg(require_value(i, argc, argv, "--shots"), "--shots");
            } else if (match(argv[i], "--paths")) {
                paths_to_file = parse_int_arg(require_value(i, argc, argv, "--paths"), "--paths");
                if (paths_to_file < 0) throw std::invalid_argument("--paths must be >= 0");
            } else if (match(argv[i], "--dummy")) {
                dummy = true;
            } else if (match(argv[i], "--greedy-order")) {
                greedy_order = parse_int_arg(require_value(i, argc, argv, "--greedy-order"), "--greedy-order");
            } else if (match(argv[i], "--seed")) {
                seed = parse_uint_arg(require_value(i, argc, argv, "--seed"), "--seed");
            } else if (match(argv[i], "--threads")) {
                num_threads = parse_int_arg(require_value(i, argc, argv, "--threads"), "--threads");
                if (num_threads < 1) throw std::invalid_argument("--threads must be >= 1");
            } else if (match(argv[i], "--free-gadgets")) {
                free_gadgets = true;
            } else if (match(argv[i], "--nf-tree")) {
                nf_tree = true;
            } else if (match(argv[i], "--merge-commuting")) {
                group_mode = std::max(group_mode, 1);
            } else if (match(argv[i], "--free-groups")) {
                group_mode = std::max(group_mode, 2);
            } else if (match(argv[i], "--two-sided")) {
                group_mode = std::max(group_mode, 3);
            } else if (match(argv[i], "--reorder")) {
                group_mode = std::max(group_mode, 4);
            } else if (match(argv[i], "--complete-readouts")) {
                complete_readouts_set = true;
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    std::string m = argv[++i];
                    if (m == "off" || m == "0") complete_readouts = 0;
                    else if (m == "z" || m == "Z" || m == "1") complete_readouts = 1;
                    else if (m == "xyz" || m == "XYZ" || m == "2") complete_readouts = 2;
                    else if (m == "joint" || m == "JOINT" || m == "3") complete_readouts = 3;
                    else throw std::invalid_argument("--complete-readouts must be off, z, xyz, or joint");
                } else {
                    complete_readouts = 2;
                }
            } else if (match(argv[i], "--group-rank-cap")) {
                rank_cap = parse_int_arg(require_value(i, argc, argv, "--group-rank-cap"), "--group-rank-cap");
                if (rank_cap < 1 || rank_cap > 63)
                    throw std::invalid_argument("--group-rank-cap must be between 1 and 63");
            } else if (match(argv[i], "--prepass")) {
                prepass_mode = parse_prepass_mode(require_value(i, argc, argv, "--prepass"));
                prepass_mode_set = true;
            } else if (match(argv[i], "--readout-only-m1")) {
                readout_only_m1 = true;
            } else if (match(argv[i], "--ro-max-states")) {
                ro_max_states = parse_int_arg(require_value(i, argc, argv, "--ro-max-states"), "--ro-max-states");
                ro_max_states_set = true;
            } else if (match(argv[i], "--ro-force-sample")) {
                ro_force_sample = true;
            } else if (match(argv[i], "--mbqc")) {
                use_mbqc = true;
                use_mbqc_set = true;
            } else if (match(argv[i], "--legacy-string")) {
                use_legacy_string = true;
            } else if (match(argv[i], "--o1")) {
                use_o1 = true;
            } else if (match(argv[i], "--vq")) {
                vq_given = true;
                virtual_qubits = parse_int_arg(require_value(i, argc, argv, "--vq"), "--vq");
            } else if (match(argv[i], "--rus-cap")) {
                rus_cap = parse_int_arg(require_value(i, argc, argv, "--rus-cap"), "--rus-cap");
                if (rus_cap < 1 || rus_cap > 52)
                    throw std::invalid_argument("--rus-cap must be between 1 and 52");
            } else if (match(argv[i], "--allow-rus-failure")) {
                allow_rus_failure = true;
            } else if (match(argv[i], "--sim-direct-rz")) {
                sim_direct_rz = true;
            } else if (match(argv[i], "--sv-fp32")) {
                sv_fp32 = true;
            } else if (match(argv[i], "--out-b8")) {
                out_b8_path = require_value(i, argc, argv, "--out-b8");
            } else if (match(argv[i], "--sv-mode")) {
                sv_mode = parse_sv_mode(require_value(i, argc, argv, "--sv-mode"));
            } else if (match(argv[i], "--max-magic")) {
                max_magic = parse_int_arg(require_value(i, argc, argv, "--max-magic"), "--max-magic");
            } else if (match(argv[i], "--cap")) {
                cap_live = parse_int_arg(require_value(i, argc, argv, "--cap"), "--cap");
                if (cap_live < 0 || task1)
                    throw std::invalid_argument("--cap needs a nonnegative integer in Task 2");
            } else if (match(argv[i], "--adaptive")) {
                cap_adaptive = true;
            } else if (match(argv[i], "--bennett")) {
                cap_bennett = true;
            } else if (match(argv[i], "--opt-sampling")) {
                cap_opt_sampling = true;
            } else if (match(argv[i], "--hw-virt")) {
                cap_hw_virt = true;
            } else if (match(argv[i], "--w-cx")) {
                cap_w_cx = parse_double_arg(require_value(i, argc, argv, "--w-cx"), "--w-cx");
                cap_w_cx_set = true; cap_hw_virt = true;
            } else if (match(argv[i], "--w-age")) {
                cap_w_age = parse_double_arg(require_value(i, argc, argv, "--w-age"), "--w-age");
                cap_w_age_set = true; cap_hw_virt = true;
            } else if (match(argv[i], "--w-fb")) {
                cap_w_fb = parse_double_arg(require_value(i, argc, argv, "--w-fb"), "--w-fb");
                cap_w_fb_set = true; cap_hw_virt = true;
            } else if (match(argv[i], "--w-var")) {
                cap_w_var = parse_double_arg(require_value(i, argc, argv, "--w-var"), "--w-var");
            } else if (match(argv[i], "--over-cap")) {
                cap_over_cap = parse_int_arg(require_value(i, argc, argv, "--over-cap"), "--over-cap");
            } else if (match(argv[i], "--over-cap-l1")) {
                cap_over_cap_l1 = parse_double_arg(require_value(i, argc, argv, "--over-cap-l1"), "--over-cap-l1");
            } else if (match(argv[i], "--max-v")) {
                cap_max_v = parse_int_arg(require_value(i, argc, argv, "--max-v"), "--max-v");
            } else if (match(argv[i], "--max-leaves")) {
                cap_max_leaves = parse_int_arg(require_value(i, argc, argv, "--max-leaves"), "--max-leaves");
            } else if (match(argv[i], "--observables")) {
                cap_observables_path = require_value(i, argc, argv, "--observables");
            } else if (match(argv[i], "--no-lower-blocks")) {
                cap_lower_blocks = false;
                lower_blocks_set = true;
            } else if (match(argv[i], "--no-partial-reduce")) {
                cap_partial_reduce = false;
            } else if (match(argv[i], "--precision")) {
                precision = parse_double_arg(require_value(i, argc, argv, "--precision"), "--precision");
                if (precision <= 0.0 || precision >= 1.0)
                    throw std::invalid_argument("--precision must lie in (0, 1)");
            } else if (match(argv[i], "--confidence")) {
                confidence_level = parse_double_arg(require_value(i, argc, argv, "--confidence"), "--confidence");
                if (confidence_level <= 0.0 || confidence_level >= 1.0)
                    throw std::invalid_argument("--confidence must lie in (0, 1)");
            } else if (match(argv[i], "--msi-name")) {
                msi_name = require_value(i, argc, argv, "--msi-name");
            } else if (match(argv[i], "--output-name")) {
                output_name = require_value(i, argc, argv, "--output-name");
            } else if (match(argv[i], "--resources-name")) {
                resources_name = require_value(i, argc, argv, "--resources-name");
            } else {
                throw std::invalid_argument(std::string("unknown option '") + argv[i] + "'");
            }
        }

        // Validate numeric ranges and cross-flag contracts.
        if (!task1) {
            if (precision <= 0.0 || precision >= 1.0)
                throw std::invalid_argument("--precision must be in (0, 1)");
            if (confidence_level <= 0.0 || confidence_level >= 1.0)
                throw std::invalid_argument("--confidence must be in (0, 1)");
        }
        if ((cap_adaptive || cap_bennett || cap_opt_sampling || cap_hw_virt || cap_over_cap > 0 ||
             !cap_observables_path.empty() || !cap_lower_blocks || !cap_partial_reduce) && cap_live < 0)
            throw std::invalid_argument("capped sampling options require --task2 --cap");
        if (cap_max_v < 1 || cap_max_v > 48)
            throw std::invalid_argument("--max-v must be between 1 and 48");
        if (cap_max_leaves < 1 || cap_max_leaves > 262144)
            throw std::invalid_argument("--max-leaves must be between 1 and 262144");
        if (cap_over_cap < 0)
            throw std::invalid_argument("--over-cap must be >= 0");
        if (cap_over_cap_l1 < 1.0)
            throw std::invalid_argument("--over-cap-l1 must be >= 1.0");
        if (cap_w_cx < 0.0 || cap_w_age < 0.0 || cap_w_fb < 0.0 || cap_w_var < 0.0)
            throw std::invalid_argument("--w-cx, --w-age, --w-fb, and --w-var must be >= 0");
        if (cap_live >= 0 && complete_readouts_set && complete_readouts != 1 && complete_readouts != 3)
            throw std::invalid_argument("--cap supports --complete-readouts joint (default) or z");
        if (ro_max_states_set && !readout_only_m1)
            throw std::invalid_argument("--ro-max-states requires --readout-only-m1");
        if (ro_force_sample && (!readout_only_m1 || task1 || cap_live < 0))
            throw std::invalid_argument("--ro-force-sample requires --task2 --cap --readout-only-m1");
        if (ro_max_states < 1000 || ro_max_states > 10000000)
            throw std::invalid_argument("--ro-max-states must be between 1000 and 10000000");
        if (readout_only_m1 && (vq_given || max_magic >= 0 || (!task1 && cap_live < 0)))
            throw std::invalid_argument("--readout-only-m1 in Task 2 requires --cap (cannot be combined with --vq or --max-magic)");
        if (readout_only_m1 && !cap_observables_path.empty())
            throw std::invalid_argument("--readout-only-m1 cannot be combined with --observables");
        if (readout_only_m1 && (use_o1 || nf_tree || dummy || cap_hw_virt || cap_over_cap > 0))
            throw std::invalid_argument("--readout-only-m1 cannot be combined with --o1, --nf-tree, --dummy, --hw-virt, --over-cap, or live/profiling backends");
        if (cap_live >= 0 && (dummy || group_mode || rank_cap != -1 ||
                              use_o1 || nf_tree || sv_mode == SvMode::Eager ||
                              sv_mode == SvMode::Lazy))
            throw std::invalid_argument("--cap uses its own compressed tableau pipeline and reduction settings");
        if (prepass_mode_set && !task1)
            throw std::invalid_argument("--prepass is a Task 1 option");
        if (task1 && group_mode == 0 && prepass_mode != PrepassMode::Off && prepass_mode != PrepassMode::Auto)
            throw std::invalid_argument("--prepass ssa|resynth|full requires --merge-commuting, --free-groups, --two-sided, or --reorder");
        if (cap_live >= 0 && vq_given)
            throw std::invalid_argument("--cap and --vq are alternative budgets");
        if (want_blast_radius || mitigate_mode != "none") {
            if (!task1)
                throw std::invalid_argument("--mitigate and --blast-radius are supported in Task 1 --mbqc only (not Task 2)");
            if (mitigate_mode != "none" && mitigate_mode != "rem" &&
                mitigate_mode != "protect-k" && mitigate_mode != "zne" && mitigate_mode != "pec")
                throw std::invalid_argument("--mitigate must be none, rem, protect-k, zne, or pec");
            if (!noisy_backend && !reference && !null_backend)
                noisy_backend = true;
        }
        if ((reference ? 1 : 0) + (null_backend ? 1 : 0) + (noisy_backend ? 1 : 0) > 1)
            throw std::invalid_argument("choose at most one of --reference-backend, --null-backend, and --noisy-backend");
        if (noisy_backend && (hw_report || dummy))
            throw std::invalid_argument("--noisy-backend cannot be combined with --hw-report or --dummy");
        if (protect_k < 0)
            throw std::invalid_argument("--protect-k must be >= 0");
        if (ov_idle_scale < 0.0)
            throw std::invalid_argument("--idle-scale must be >= 0");
        if (use_legacy_string && !task1)
            throw std::invalid_argument("--legacy-string is a Task 1 option");
        if (use_legacy_string && (use_mbqc_set || use_o1))
            throw std::invalid_argument("--legacy-string cannot be combined with --mbqc or --o1");
        if (use_mbqc_set && use_o1)
            throw std::invalid_argument("--mbqc and --o1 are alternative pipelines");
        if (task1 && !use_o1 && !use_legacy_string)
            use_mbqc = true;
        if (noisy_backend && task1 && !use_mbqc && !use_o1 && !use_legacy_string) {
            use_mbqc = true;
        }
        if (min_area && (!task1 || group_mode < 4))
            throw std::invalid_argument("--min-area requires --task1 --reorder");
        if (batch_readout != BatchReadoutMode::Off && (!task1 || !use_mbqc || cap_live >= 0))
            throw std::invalid_argument("--batch-readout requires default Task 1 (--mbqc)");
        if ((target_width >= 0 && (!task1 || (group_mode < 4 && batch_readout == BatchReadoutMode::Off))) ||
            (reorder_opt != ReorderOpt::Width && (!task1 || group_mode < 4)))
            throw std::invalid_argument("--target-width and --opt require --task1 --reorder");
        if (pivot_max_age < 0)
            throw std::invalid_argument("--max-age must be >= 0");
        if (pivot_age_weight < 0.0)
            throw std::invalid_argument("--age-weight must be >= 0");
        if (pivot_horizon < 1 || pivot_horizon > 3)
            throw std::invalid_argument("--horizon must be between 1 and 3");
        if (hw_report) {
            profile_latency = true;
            if (task1 && !use_mbqc && !use_o1 && !use_legacy_string && !dummy) {
                use_mbqc = true;
            }
        }
        // Pre-validate JSON output path without truncating any existing file on error.
        if (!json_out_path.empty() && json_out_path != "-") {
            const bool existed = std::filesystem::exists(json_out_path);
            std::ofstream jf_test(json_out_path, std::ios::app);
            if (!jf_test)
                throw std::runtime_error("cannot open JSON output file: " + json_out_path);
            jf_test.close();
            if (!existed) {
                std::error_code ec;
                std::filesystem::remove(json_out_path, ec);
            }
        }
        std::ostream& out = (json_out_path == "-") ? std::cerr : std::cout;
        const unsigned effective_seed = resolve_effective_seed(seed);
        seed = effective_seed;

        const bool want_routed = !hw_profile_path.empty() || !target_arch.empty();
        hw::DeviceProfile dev_profile;
        if (want_routed) {
            dev_profile = !hw_profile_path.empty()
                ? hw::load_device_profile_json(hw_profile_path)
                : hw::preset_device_profile(target_arch);
            if (!hw_profile_path.empty() && !target_arch.empty() &&
                !dev_profile.arch_preset.empty() &&
                hw::detail_hw::to_lower(dev_profile.arch_preset) != hw::detail_hw::to_lower(target_arch)) {
                throw std::invalid_argument("--hw-profile arch_preset ('" + dev_profile.arch_preset +
                                            "') conflicts with --target-arch '" + target_arch + "'");
            }
            const std::string eff_arch = !target_arch.empty()
                ? hw::detail_hw::to_lower(target_arch)
                : hw::detail_hw::to_lower(dev_profile.arch_preset);
            if (eff_arch == "ion-qccd") {
                if (!pivot_policy_set) pivot_policy = PivotPolicy::Weighted;
                if (!age_weight_set && !pivot_policy_set) pivot_age_weight = 0.5;
                if (!lower_blocks_set && cap_live >= 0) cap_lower_blocks = false;
            } else if (eff_arch == "neutral-atom") {
                if (!pivot_policy_set) pivot_policy = PivotPolicy::Deadline;
                if (!max_age_set && !pivot_policy_set) pivot_max_age = 12;
                if (!lower_blocks_set && cap_live >= 0) cap_lower_blocks = false;
            } else if (eff_arch == "sc-heavyhex") {
                if (!pivot_policy_set) pivot_policy = PivotPolicy::HwAware;
                if (!opt_set && task1 && group_mode >= 4) {
                    if (target_width >= 0) {
                        reorder_opt = ReorderOpt::FeedbackDepth;
                        out << "Note: sc-heavyhex default applied (--opt feedback-depth).\n";
                    } else if (!min_area) {
                        min_area = true;
                        out << "Note: sc-heavyhex default applied (--min-area).\n";
                    }
                }
            } else if (eff_arch == "ftqc-lattice") {
                if (!pivot_policy_set) pivot_policy = PivotPolicy::Lookahead;
                if (!horizon_set && !pivot_policy_set) pivot_horizon = 2;
                if (!lower_blocks_set && cap_live >= 0) cap_lower_blocks = false;
            } else if (!target_arch.empty()) {
                throw std::invalid_argument(
                    "--target-arch must be ion-qccd, neutral-atom, sc-heavyhex, or ftqc-lattice");
            }
            if (task1 && !use_mbqc && !use_o1 && !use_legacy_string && !dummy) {
                use_mbqc = true;
            }
        }
        const bool want_profiler = profile_latency || hw_report || !trace_shot_path.empty();
        const bool want_backend = reference || null_backend || noisy_backend || want_routed || want_profiler;
        if (!task1) {
            if (sim_direct_rz)
                throw std::invalid_argument("--sim-direct-rz is a Task 1 CPU simulator option only (not supported in Task 2)");
            if (sv_fp32)
                throw std::invalid_argument("--sv-fp32 is a Task 1 CPU simulator option only (not supported in Task 2)");
            if (!out_b8_path.empty())
                throw std::invalid_argument("--out-b8 is a Task 1 option only (not supported in Task 2)");
        } else {
            const bool compact_cpu_eligible =
                use_mbqc && !use_o1 && !use_legacy_string &&
                greedy_order < 0 && paths_to_file <= 0 &&
                (sv_mode == SvMode::Auto || sv_mode == SvMode::Compressed);
            if (sim_direct_rz && (!compact_cpu_eligible || want_backend || readout_only_m1))
                throw std::invalid_argument(
                    "--sim-direct-rz requires default Task 1 CompactTableau (--mbqc) CPU execution "
                    "(incompatible with --legacy-string, --o1, --greedy-order, --paths, --sv-mode eager/lazy, "
                    "--readout-only-m1, and live/profiling backends)");
            if (sv_fp32 && (!compact_cpu_eligible || want_backend || readout_only_m1))
                throw std::invalid_argument(
                    "--sv-fp32 requires default Task 1 CompactTableau (--mbqc) compressed CPU execution "
                    "(incompatible with --legacy-string, --o1, --greedy-order, --paths, --sv-mode eager/lazy, "
                    "--readout-only-m1, and live/profiling backends)");
            if (!out_b8_path.empty() && (readout_only_m1 || use_o1 || null_backend))
                throw std::invalid_argument(
                    "--out-b8 cannot be combined with --readout-only-m1, --o1, or --null-backend");
        }
        if (readout_only_m1 && want_backend)
            throw std::invalid_argument("--readout-only-m1 cannot be combined with live/profiling backends");
        if (want_backend && (num_threads != 1 || dummy || use_o1 ||
                             (sv_mode != SvMode::Auto && sv_mode != SvMode::Compressed) ||
                             (task1 ? (!use_mbqc || cap_live >= 0) : (cap_live < 0 || use_mbqc))))
            throw std::invalid_argument(
                dummy
                    ? "use --null-backend --profile-latency (without --dummy) to profile controller latency"
                    : "live/profiling backends need default Task 1 (--mbqc) or --task2 --cap, compressed mode, one thread");

        // Stage circuit into scratch or explicit --work-dir if requested (or single-file .qasm mode).
        if (!work_dir_arg.empty() || use_scratch) {
            const std::filesystem::path src_file(orig_input_path);
            if (!std::filesystem::exists(src_file))
                throw std::runtime_error("input circuit not found: " + orig_input_path);
            std::filesystem::path wd;
            if (!work_dir_arg.empty()) {
                wd = work_dir_arg;
                std::filesystem::create_directories(wd);
            } else {
                wd = scratch_guard.create();
            }
            const std::filesystem::path dst_file = wd / (circuit + ".qasm");
            std::error_code ec;
            if (!std::filesystem::equivalent(src_file, dst_file, ec)) {
                std::filesystem::copy_file(src_file, dst_file,
                                           std::filesystem::copy_options::overwrite_existing);
            }
            dir = wd.string();
            if (!dir.empty() && dir.back() != '/') dir += '/';
        }

        pivot_policy_default() = pivot_policy;
        batch_readout_default() = batch_readout;
        batch_width_cap_default() = (target_width > 0) ? target_width : 0;
        QuCirc::sim_direct_rz_default() = sim_direct_rz;
        sv_fp32_default() = sv_fp32;
        out_b8_path_default() = out_b8_path;
        pivot_max_age_default() = pivot_max_age;
        pivot_age_weight_default() = pivot_age_weight;
        pivot_horizon_default() = pivot_horizon;
        min_area_mode() = min_area;
        target_width_budget() = target_width;
        reorder_opt_mode() = reorder_opt;
        reorder_exact_k_default() = reorder_exact_k;

        NoiseConfig noise_cfg;
        LiveBackend* active_backend = nullptr;
        if (want_backend) {
            if (noisy_backend) {
                const uint64_t nseed = seed ? static_cast<uint64_t>(seed) : 12345ULL;
                const std::string np = hw::detail_hw::to_lower(noise_preset);
                if (np == "helios") noise_cfg = NoiseConfig::helios(nseed);
                else if (np == "sc") noise_cfg = NoiseConfig::from_device_profile(hw::preset_device_profile("sc-heavyhex"), nseed);
                else if (np == "ion") noise_cfg = NoiseConfig::from_device_profile(hw::preset_device_profile("ion-qccd"), nseed);
                else if (np == "none") noise_cfg = NoiseConfig::noiseless(nseed);
                else if (!np.empty()) throw std::invalid_argument("--noise-preset must be helios, sc, ion, or none");
                else if (want_routed) noise_cfg = NoiseConfig::from_device_profile(dev_profile, nseed);
                else noise_cfg = NoiseConfig::helios(nseed);

                const std::string no = hw::detail_hw::to_lower(noise_only);
                if (no == "2q") { noise_cfg.enable_1q = noise_cfg.enable_ro = noise_cfg.enable_idle = false; }
                else if (no == "mcmr") { noise_cfg.enable_1q = noise_cfg.enable_2q = noise_cfg.enable_idle = false; }
                else if (no == "t2") { noise_cfg.enable_1q = noise_cfg.enable_2q = noise_cfg.enable_ro = false; }
                else if (no != "all") throw std::invalid_argument("--noise-only must be all, 2q, mcmr, or t2");

                if (ov_eps_1q >= 0.0) noise_cfg.eps_1q = ov_eps_1q;
                if (ov_eps_2q >= 0.0) noise_cfg.eps_2q = ov_eps_2q;
                if (ov_eps_ro >= 0.0) noise_cfg.eps_ro = ov_eps_ro;
                if (ov_t1_us >= 0.0) noise_cfg.t1_us = ov_t1_us;
                if (ov_t2_us >= 0.0) noise_cfg.t2_us = ov_t2_us;
                noise_cfg.idle_scale = ov_idle_scale;
                if (mitigate_mode == "rem" && !noise_cfg.enable_ro)
                    throw std::invalid_argument("--mitigate rem requires readout noise to be enabled (incompatible with --noise-only " + no + ")");
                if (mitigate_mode == "zne" &&
                    (!noise_cfg.enable_idle || (noise_cfg.t1_us <= 0.0 && noise_cfg.t2_us <= 0.0)))
                    throw std::invalid_argument("--mitigate zne requires idle noise to be enabled (incompatible with --noise-only " + no + " or T1=T2=0)");
                if (mitigate_mode == "pec") noise_cfg.pec_enabled = true;
                noisy_adapter = std::make_unique<NoisyLiveBackend>(noise_cfg);
            }
            LiveBackend& raw_base = noisy_backend
                ? static_cast<LiveBackend&>(*noisy_adapter)
                : (null_backend
                    ? static_cast<LiveBackend&>(null_adapter)
                    : static_cast<LiveBackend&>(ref_adapter));
            LiveBackend* chain = &raw_base;
            if (want_routed) {
                routed_adapter = std::make_unique<RoutedLiveBackend>(*chain, std::move(dev_profile));
                routed_adapter->set_pivot_policy(pivot_policy_name(pivot_policy));
                chain = routed_adapter.get();
            }
            if (want_profiler) {
                const char* bname = noisy_backend ? "noisy-trajectory"
                    : (null_backend ? "null-controller" : "cpu-reference");
                prof_adapter = std::make_unique<ProfilingBackend>(*chain, bname);
                if (!trace_shot_path.empty()) prof_adapter->set_trace_file(trace_shot_path);
                if (hw_report) {
                    hw_adapter = std::make_unique<HwReportBackend>(*prof_adapter);
                    active_backend = hw_adapter.get();
                } else {
                    active_backend = prof_adapter.get();
                }
            } else {
                active_backend = chain;
            }
        }

        auto write_json_file = [&](const std::string& content) {
            if (json_out_path.empty()) return;
            if (json_out_path == "-") {
                std::cout << content << "\n";
            } else {
                std::ofstream jf(json_out_path);
                if (!jf) throw std::runtime_error("cannot open JSON output file: " + json_out_path);
                jf << content << "\n";
            }
        };
        auto hw_ctrl_step_us = [&]() -> double {
            if (ctrl_step_us_set) return ctrl_step_us_arg;
            return (prof_adapter && prof_adapter->inter_step_count() > 0)
                ? prof_adapter->inter_step_p50_us() : 0.0;
        };
        auto hw_ctrl_step_source = [&]() -> const char* {
            if (ctrl_step_us_set) return "user";
            return (prof_adapter && prof_adapter->inter_step_count() > 0)
                ? "measured_p50" : "none";
        };
        auto routed_host_ctrl_us = [&]() -> double {
            return hw_ctrl_step_us();
        };
        auto routed_inc_rt = [&]() -> bool {
            return (!ctrl_step_us_set) && (prof_adapter != nullptr);
        };
        if (task1) {
            if (shots < 1) throw std::invalid_argument("--shots must be at least 1");

            out << "=== PBC Compilation (Task 1"
                << (use_mbqc ? ", MBQC" : use_o1 ? ", O1" : "")
                << ") ===\n"
                << "Circuit: " << orig_input_path << "\n"
                << "Shots: " << shots << "  Seed: " << seed
                << "  Greedy order: " << greedy_order
                << "  Dummy: " << (dummy ? "yes" : "no")
                << "  Threads: " << num_threads << "\n\n";

            QuCirc::free_gadgets_default() = free_gadgets;
            QuCirc::group_mode_default() = group_mode;
            prepass_mode_default() = prepass_mode;
            complete_readouts_mode() = complete_readouts;
            if (rank_cap > 0) group_rank_cap() = rank_cap;
            ReadoutOnlyM1Result ro_res;
            bool ro_ran = false;
            auto append_ro_json = [&](std::ostringstream& js) {
                if (!ro_ran) return;
                js << ",\"readout_only_m1\":{\"eligible\":" << (ro_res.eligible ? "true" : "false")
                   << ",\"method\":\"" << json_escape(ro_res.method) << "\""
                   << ",\"skip_reason\":\"" << json_escape(ro_res.skip_reason) << "\""
                   << ",\"magic_in\":" << ro_res.prog.magic_in
                   << ",\"magic_out\":" << ro_res.prog.magic_out
                   << ",\"n_aux\":" << ro_res.prog.n_aux
                   << ",\"d_x\":" << ro_res.d_x
                   << ",\"w_joint\":" << ro_res.w_joint
                   << ",\"w_pc\":" << ro_res.w_pc
                   << ",\"w_pc_phys\":" << ro_res.w_pc_phys
                   << ",\"w_sim\":" << ro_res.w_sim
                   << ",\"w_ret\":" << ro_res.w_ret
                   << ",\"w_phys_held\":" << ro_res.w_phys_held
                   << ",\"l1c_status\":\"" << json_escape(ro_res.l1c_status) << "\""
                   << ",\"l2_status\":\"" << json_escape(ro_res.l2_status) << "\""
                   << ",\"fourier_status\":\"" << json_escape(ro_res.fourier_status) << "\""
                   << ",\"l2_max_states\":" << ro_res.l2_max_states
                   << ",\"fourier_peak_entries\":" << ro_res.fourier_peak_entries
                   << ",\"fourier_support\":" << ro_res.fourier_support
                   << ",\"n_discards\":" << ro_res.n_discards
                   << ",\"n_pairs_cand\":" << ro_res.n_pairs_cand
                   << ",\"n_pairs_chosen\":" << ro_res.n_pairs_chosen
                   << ",\"span_before\":" << ro_res.span_before
                   << ",\"span_after\":" << ro_res.span_after
                   << ",\"compile_ms\":" << std::setprecision(3) << ro_res.compile_ms;
                if (ro_res.has_c_mix) {
                    js << ",\"c_mix1\":" << std::setprecision(6) << ro_res.c_mix1
                       << ",\"c_mix2\":" << ro_res.c_mix2
                       << ",\"c_mix1_le_1\":" << (ro_res.c_mix1_le_1 ? "true" : "false")
                       << ",\"c_mix2_le_1\":" << (ro_res.c_mix2_le_1 ? "true" : "false");
                }
                if (ro_res.c_block >= 0.0) {
                    js << ",\"c_block\":" << std::setprecision(6) << ro_res.c_block
                       << ",\"c_block_le_1\":" << (ro_res.c_block_le_1 ? "true" : "false")
                       << ",\"n_block_switch\":" << ro_res.n_block_switch
                       << ",\"n_block_tri\":" << ro_res.n_block_tri;
                }
                if (ro_res.has_exact_exp_o) {
                    js << ",\"exact_exp_o\":" << std::setprecision(17) << ro_res.exact_exp_o
                       << ",\"exact_prob1\":" << std::setprecision(17) << ro_res.exact_prob1;
                    if (ro_res.exact_mu.valid) {
                        js << ",\"exact_mu_a_hex\":\"" << json_escape(ro_res.exact_mu.a_hex) << "\""
                           << ",\"exact_mu_b_hex\":\"" << json_escape(ro_res.exact_mu.b_hex) << "\""
                           << ",\"exact_mu_exp2\":" << ro_res.exact_mu.exp2;
                    }
                }
                js << "}";
            };
            MsiResult pre_msi;
            const MsiResult* prebuilt = nullptr;
            double pre_msi_time_s = 0.0;
            if (readout_only_m1) {
                QuCirc qc_ro(dir, circuit);
                ReadoutOnlyM1Options ro_opts;
                ro_opts.max_states_l2 = ro_max_states;
                ro_opts.max_states_fourier = ro_max_states;
                ro_res = compile_readout_only_m1_qasm(qc_ro, ro_opts);
                ro_ran = true;
                // No-regression guard: if a custom RO sampler has w_sim > 0 and standard
                // reduction predicts a strictly smaller peak (including W=0 elimination),
                // fall back to standard Task 1 reusing pre_msi.
                if (ro_res.uses_custom_sampler() && ro_res.w_sim > 0 && group_mode >= 1) {
                    const auto t_msi0 = std::chrono::steady_clock::now();
                    QuCirc qc_chk(dir, circuit);
                    qc_chk.set_rus_cap(rus_cap);
                    pre_msi = qc_chk.msi_circuit(dir, msi_name, false);
                    pre_msi_time_s = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_msi0).count();
                    prebuilt = &pre_msi;
                    int std_pred_w = ro_res.w_sim;
                    if (pre_msi.group.ran) {
                        if (pre_msi.group.magic_out == 0 && pre_msi.group.rot_out == 0)
                            std_pred_w = 0;
                        else if (group_mode >= 3)
                            std_pred_w = pre_msi.group.cut_after + 1;
                    }
                    if (pre_msi.group.ran && std_pred_w < ro_res.w_sim) {
                        ro_res.method = "fallback";
                        ro_res.w_sim = std_pred_w;
                        ro_res.w_ret = std::max(0, std_pred_w - 1);
                        ro_res.w_phys_held = std_pred_w;
                    }
                }
                out << "Readout-only m=1 (--readout-only-m1): method=" << ro_res.method;
                if (!ro_res.eligible) {
                    out << " (skipped: " << ro_res.skip_reason << ")\n\n";
                } else {
                    out << "  magic " << ro_res.prog.magic_in << " -> " << ro_res.prog.magic_out
                        << " (aux=" << ro_res.prog.n_aux << ")"
                        << "  W_joint=" << ro_res.w_joint
                        << "  W_sim=" << ro_res.w_sim
                        << "  W_ret=" << ro_res.w_ret
                        << "  W_phys_held=" << ro_res.w_phys_held
                        << "  compile=" << std::fixed << std::setprecision(2) << ro_res.compile_ms << " ms";
                    if (ro_res.has_c_mix) {
                        out << "  C_mix1=" << std::setprecision(4) << ro_res.c_mix1
                            << "  C_mix2=" << ro_res.c_mix2;
                    }
                    if (ro_res.c_block >= 0.0) {
                        out << "  C_block=" << std::setprecision(4) << ro_res.c_block;
                    }
                    if (ro_res.has_exact_exp_o) {
                        out << "  <O>=" << std::setprecision(6) << ro_res.exact_exp_o;
                    }
                    out << "\n\n";
                }
                if (ro_res.uses_custom_sampler()) {
                    const auto rs = sample_readout_only_m1(ro_res, shots, seed, ro_opts);
                    out << "=== Readout-only m=1 execution ===\n"
                        << "Method: " << ro_res.method
                        << "  Shots: " << rs.shots
                        << "  Observed W_sim: " << rs.w_sim_observed
                        << "  W_ret: " << rs.w_ret_observed
                        << "  W_phys_held: " << rs.w_phys_held_observed << "\n"
                        << "Time: " << std::fixed << std::setprecision(6) << rs.wall_s << " s"
                        << "  (per shot: " << rs.wall_s / rs.shots << " s)\n\n"
                        << "Histogram:\n";
                    if (rs.count0 > 0) out << "  0 : " << rs.count0 << "\n";
                    if (rs.count1 > 0) out << "  1 : " << rs.count1 << "\n";
                    if (!json_out_path.empty()) {
                        std::ostringstream js;
                        js << std::fixed << std::setprecision(6)
                           << "{\"schema\":1,\"version\":\"" PBC_MINMEM_VERSION "\",\"task\":\"task1\""
                           << ",\"circuit\":\"" << json_escape(orig_input_path) << "\""
                           << ",\"pipeline\":\"readout_only_m1\""
                           << ",\"backend\":\"cpu\",\"synthetic\":false,\"result_kind\":\"physical\""
                           << ",\"dummy\":false"
                           << ",\"shots\":" << shots
                           << ",\"seed\":" << seed
                           << ",\"threads\":1"
                           << ",\"group_mode\":" << group_mode
                           << ",\"complete_readouts\":" << complete_readouts
                           << ",\"q_count\":" << ro_res.prog.n
                           << ",\"t_count\":" << ro_res.prog.magic_out
                           << ",\"live_probe\":" << rs.live_probe
                           << ",\"sv_max_live\":" << rs.sv_max_live
                           << ",\"offline_compile_ms\":" << std::setprecision(3) << ro_res.compile_ms
                           << ",\"shots_wall_s\":" << std::setprecision(6) << rs.wall_s;
                        append_ro_json(js);
                        js << ",\"histogram\":{";
                        bool first_h = true;
                        if (rs.count0 > 0) { js << "\"0\":" << rs.count0; first_h = false; }
                        if (rs.count1 > 0) { if (!first_h) js << ","; js << "\"1\":" << rs.count1; }
                        js << "}}";
                        write_json_file(js.str());
                    }
                    return 0;
                }
            }
            if (free_gadgets || nf_tree || group_mode || (prepass_mode_set && prepass_mode != PrepassMode::Off) ||
                !export_schedule_path.empty()) {
                if (!prebuilt) {
                    const auto t_msi0 = std::chrono::steady_clock::now();
                    QuCirc qc(dir, circuit);
                    qc.set_rus_cap(rus_cap);
                    if (!export_schedule_path.empty()) qc.set_capture_schedule(true);
                    pre_msi = qc.msi_circuit(dir, msi_name, false);
                    pre_msi_time_s = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_msi0).count();
                    prebuilt = &pre_msi;
                }
                if (!export_schedule_path.empty() && pre_msi.has_schedule) {
                    std::ofstream sf(export_schedule_path);
                    if (!sf.is_open())
                        throw std::runtime_error("Cannot open --export-schedule file: " + export_schedule_path);
                    sf << compiled_schedule_to_json(pre_msi.schedule);
                }
                const MsiResult& msi = pre_msi;
                if (msi.prepass.ran && msi.prepass.winner != "baseline") {
                    const PrepassStats& pp = msi.prepass;
                    out << "Prepass (--prepass " << pp.mode << "): selected " << pp.winner
                        << " (wires " << pp.q_in << " -> " << pp.q_out;
                    if (pp.ssa_splits > 0) out << ", ssa_splits=" << pp.ssa_splits;
                    if (pp.resynth_iters > 0) {
                        out << ", resynth_iters=" << pp.resynth_iters
                            << ", subspace_subs=" << pp.resynth_subspace_subs;
                        if (pp.resynth_radical_clusters > 0) out << ", radical=" << pp.resynth_radical_clusters;
                        if (pp.resynth_clique_clusters > 0) out << ", clique=" << pp.resynth_clique_clusters;
                        if (pp.resynth_todd_clusters > 0) out << ", todd=" << pp.resynth_todd_clusters;
                    }
                    out << ", " << std::fixed << std::setprecision(1) << pp.prepass_ms << " ms)\n";
                }
                if (group_mode) {
                    const GroupPassStats& g = msi.group;
                    out << (group_mode == 4 ? "Reordered two-sided (--reorder): "
                            : group_mode == 3 ? "Two-sided (--two-sided): "
                            : group_mode == 2 ? "Free groups (--free-groups): "
                                              : "Commuting merge (--merge-commuting): ");
                    if (!g.ran)
                        out << "pass skipped: " << g.skip << "\n";
                    else {
                        out << g.groups << " T-group(s) (largest " << g.max_group << "); "
                            << g.merged << " T gate(s) merged";
                        if (group_mode >= 2)
                            out << ", " << g.deleted_t << " deleted; CS/CCZ blocks: "
                                << g.blocks_deleted << " deleted, " << g.blocks_reduced
                                << " reduced (" << g.blocks_pauli << " with a Pauli correction); "
                                << g.n_aux << " auxiliary measurement(s)";
                        if (group_mode >= 3) {
                            out << ", of which " << g.n_early << " early readout(s)";
                            if (g.n_completed > 0)
                                out << " (" << g.n_completed << " unread qubit(s) completed)";
                        }
                        if (group_mode == 4)
                            out << "; order: " << g.moved << " magic gate(s) moved, predicted "
                                << "register " << g.cut_before << " -> " << g.cut_after
                                << " (area " << g.area_before << " -> " << g.area_after << ")"
                                << " (+1 while a gadget is measured), "
                                << g.frame_lines << " net Clifford line(s)";
                        out << "; magic qubits " << g.magic_in << " -> " << g.magic_out;
                        if (g.rot_in > 0)
                            out << "; rotations " << g.rot_in << " -> " << g.rot_out
                                << " (" << g.rot_deleted << " free, deleted)";
                        out << "\n";
                    }
                }
                if (free_gadgets) {
                    out << "Free gadgets (--free-gadgets): ";
                    if (!msi.free_skip.empty())
                        out << "pass skipped: " << msi.free_skip << "\n";
                    else {
                        out << msi.free_pass << " T-type gadget(s) deleted (magic indices";
                        for (int k : msi.free_removed) out << " " << k;
                        out << (msi.free_removed.empty() ? " none" : "") << ")";
                        if (msi.free_blocks > 0)
                            out << "; " << msi.free_blocks << " CS/CCZ block(s) reduced to "
                                << "Clifford (" << msi.free_block_qubits
                                << " magic qubits removed, " << msi.n_aux
                                << " auxiliary Z measurement(s))";
                        out << "; " << msi.t_count << " magic qubits left\n";
                    }
                }
                if (nf_tree) {
                    try {
                        const NfTree tree = build_nf_tree(msi);
                        std::filesystem::create_directories(dir + "output");
                        write_nf_tree(tree, dir + "output/NF_tree.txt");
                        out << "NF tree (--nf-tree): " << tree.t_count << " magic qubits, r = "
                            << tree.r << ", A = " << tree.A << ", D = " << tree.D
                            << ", adaptive layers " << tree.layers << " (DAG depth "
                            << tree.depth_dag << ")"
                            << (use_scratch ? " (scratch; pass --work-dir to keep file)\n"
                                            : (" -> " + dir + "output/NF_tree.txt\n"));
                    } catch (const std::runtime_error& e) {
                        out << "NF tree (--nf-tree): skipped: " << e.what() << "\n";
                    }
                }
                out << "\n";
            }

            BlastRadiusReport blast_rep;
            bool ran_blast = false;
            if (use_mbqc && (want_blast_radius || mitigate_mode == "protect-k")) {
                blast_rep = run_blast_radius_profile(
                    dir, circuit, prebuilt, std::min(shots, 512), seed, rus_cap, protect_k);
                ran_blast = true;
                if (mitigate_mode == "protect-k" && noisy_adapter) {
                    noise_cfg.protect_steps = blast_rep.top_k_feedback;
                    noisy_adapter->set_config(noise_cfg);
                }
            }

            PbcResult result;
            if (use_mbqc) {
                result = run_pbc_mbqc_prebuilt(dir, circuit, msi_name, output_name,
                                               resources_name, shots, paths_to_file,
                                               dummy, greedy_order, seed, num_threads,
                                               false, rus_cap, sv_mode, prebuilt,
                                               active_backend);
            } else if (use_o1) {
                result = run_pbc_o1_prebuilt(dir, circuit, msi_name, output_name,
                                             resources_name, shots, paths_to_file,
                                             dummy, greedy_order, seed, num_threads,
                                             false, prebuilt);
            } else {
                result = run_pbc_prebuilt(dir, circuit, msi_name, output_name,
                                          resources_name, shots, paths_to_file,
                                          dummy, greedy_order, seed, num_threads,
                                          false, rus_cap, sv_mode, prebuilt);
            }

            out << "\n=== Circuit after preprocessing (includes auxiliary wires) ===\n"
                << "Qubits: " << result.q_count
                << (result.n_cs + result.n_ccz + result.n_rot + result.n_rot_input > 0
                        ? "  T-gates: " + std::to_string(result.n_t) +
                          "  CS: " + std::to_string(result.n_cs) +
                          "  CCZ: " + std::to_string(result.n_ccz) +
                          (result.n_rot_input > 0
                               ? "  rotations: " + std::to_string(result.n_rot) +
                                 (result.n_rot != result.n_rot_input
                                      ? " of " + std::to_string(result.n_rot_input) +
                                            " after merging"
                                      : std::string()) +
                                 " (ladder qubits " + std::to_string(result.n_rus_qubits) + ")"
                               : std::string()) +
                          "  magic qubits: " + std::to_string(result.t_count)
                        : "  T-gates: " + std::to_string(result.t_count))
                << "  CNOTs: " << result.cx_count
                << "  H+S: " << result.hs_count << "\n"
                << "Measurements (gadgetized): " << result.nr_mmts << "\n"
                << "\n=== Compiled PBC (avg over "
                << shots << " shots) ===\n"
                << "Total magic+ancilla qubits: " << result.compiled_qubits
                << "  Measured Paulis: " << result.num_measured << "\n"
                << "Depth: " << result.compiled_depth
                << "  H+S: " << result.compiled_hs
                << "  CNOTs: " << result.compiled_cx << "\n";
            const bool want_report_only = null_backend || dummy;
            if (result.n_rus_qubits > 0) {
                const double rus_p_bound = rus_per_shot_failure_bound(result.n_rot, rus_cap);
                out << "Gadget measurements per shot: " << result.avg_gadget_meas
                    << "  RUS failures: " << result.rus_failures
                    << "  Failed shots: " << result.rus_failed_shots << "/" << shots
                    << "  Per-shot failure bound <= " << std::scientific << rus_p_bound
                    << std::defaultfloat << "\n";
                if (result.rus_failures > 0) {
                    std::cerr << "WARNING: " << result.rus_failures
                              << " capped RUS ladder failure(s) in " << result.rus_failed_shots
                              << "/" << shots << " shot(s) (rus_cap=" << rus_cap
                              << ", per-shot bound <= " << std::scientific << rus_p_bound
                              << std::defaultfloat << "); outcomes are biased relative to the ideal circuit.\n";
                }
            }
            if (result.n_rot > 0 || sv_mode != SvMode::Auto)
                out << "Live magic register (compressed statevector, probe shot): "
                    << result.live_probe << " qubits\n";
            if (result.skel.valid && (result.n_rot > 0 || sv_mode != SvMode::Auto))
                out << "Dephased skeleton: A = " << result.skel.A
                    << ", D = " << result.skel.D << " per shot, r = g - "
                    << result.skel.offset << "; shots that differ: "
                    << result.shots_skel_mismatch << "\n";
            if (result.shots_skel_mismatch > 0)
                std::cerr << "WARNING: " << result.shots_skel_mismatch
                          << " shot(s) differed from dephased skeleton counts (A, D, or r)\n";
            if (!dummy && result.sv_mode == SvMode::Compressed &&
                (result.n_rot > 0 || sv_mode != SvMode::Auto))
                out << "Statevector: compressed, largest live register "
                    << result.sv_max_live << " qubits\n";

            if (use_o1) {
                out << "\n=== O1 Weight Statistics ===\n"
                    << "Avg magic weight: " << result.avg_magic_weight << "\n";
            }

            out << "\nTime: " << result.total_time_s << " s"
                << "  (per shot: " << result.total_time_s / shots << " s)\n\n";
            if (null_backend) {
                out << "Histogram: (omitted -- synthetic --null-backend dry run; no physical outcomes)\n";
            } else if (!out_b8_path.empty()) {
                out << "Histogram: (written in Stim .b8 format to " << out_b8_path << ")\n";
            } else {
                out << "Histogram:\n";
                for (const auto& [outcome, count] : result.histogram) {
                    out << "  " << outcome << " : " << count << "\n";
                }
            }

            const double offline_compile_ms = (pre_msi_time_s + result.compile_time_s) * 1e3;
            if (prof_adapter) prof_adapter->set_offline_compile_ms(offline_compile_ms);

            RemResult rem_res;
            IdleZneResult zne_res;
            PecResult pec_res;
            double noisy_se = 0.0;
            const double noisy_exp_z = mean_exp_z_from_bits(result.shot_first_bit, &noisy_se);
            if (use_mbqc && noisy_adapter) {
                if (mitigate_mode == "rem") {
                    if (!ran_blast) {
                        blast_rep = run_blast_radius_profile(dir, circuit, prebuilt, 1, seed, rus_cap, 0);
                    }
                    rem_res = stage_a_rem_exp_z(noisy_exp_z, noise_cfg.eps_ro, blast_rep.active_frame_reads);
                    out << "\n=== Stage A Frame-Only REM ===\n"
                        << std::fixed << std::setprecision(5)
                        << "Noisy <Z0>: " << rem_res.noisy_exp_z
                        << "  Active frame reads: " << rem_res.active_frame_reads
                        << "  Scale: " << rem_res.scale_factor
                        << "  REM <Z0>: " << rem_res.mitigated_exp_z << "\n";
                } else if (mitigate_mode == "zne") {
                    zne_res = run_idle_zne(dir, circuit, prebuilt, noise_cfg, shots, seed, rus_cap);
                    out << "\n=== Stage C Idle ZNE ===\n"
                        << std::fixed << std::setprecision(5)
                        << "E(1x)=" << zne_res.e1 << " E(2x)=" << zne_res.e2 << " E(3x)=" << zne_res.e3
                        << "  Linear=" << zne_res.linear << " +/- " << zne_res.linear_se
                        << "  Quadratic=" << zne_res.quadratic << " +/- " << zne_res.quadratic_se << "\n";
                } else if (mitigate_mode == "pec") {
                    pec_res = compute_pec_exp_z(result.shot_first_bit, noisy_adapter->shot_pec_weights());
                    out << "\n=== Stage C Local PEC ===\n"
                        << std::fixed << std::setprecision(5)
                        << "PEC <Z0>: " << pec_res.exp_z << " +/- " << pec_res.stderr_est
                        << "  (mean |w|=" << pec_res.mean_abs_weight << ")\n";
                }
            }
            if (ran_blast && want_blast_radius) blast_rep.print_table(out);
            const double rus_p_bound = (result.n_rus_qubits > 0) ? rus_per_shot_failure_bound(result.n_rot, rus_cap) : 0.0;
            if (!json_out_path.empty()) {
                std::ostringstream js;
                js << std::fixed << std::setprecision(6)
                   << "{\"schema\":1,\"version\":\"" PBC_MINMEM_VERSION "\",\"task\":\"task1\""
                   << ",\"circuit\":\"" << json_escape(orig_input_path) << "\""
                   << ",\"pipeline\":\"" << (use_mbqc ? "mbqc" : use_o1 ? "o1" : "string") << "\""
                   << ",\"backend\":\"" << (noisy_backend ? "noisy" : null_backend ? "null" : reference ? "reference" : dummy ? "dummy" : "cpu") << "\""
                   << ",\"synthetic\":" << (want_report_only ? "true" : "false")
                   << ",\"result_kind\":\"" << (null_backend ? "synthetic_profile" : (dummy ? "synthetic_dummy" : (noisy_backend ? "noisy" : "physical"))) << "\""
                   << ",\"dummy\":" << (dummy ? "true" : "false")
                   << ",\"shots\":" << shots
                   << ",\"seed\":" << seed
                   << ",\"threads\":" << num_threads
                   << ",\"group_mode\":" << group_mode
                   << ",\"complete_readouts\":" << complete_readouts
                   << ",\"min_area\":" << (min_area ? "true" : "false")
                   << ",\"pivot_policy\":\"" << pivot_policy_name(pivot_policy) << "\""
                   << ",\"batch_readout\":\"" << batch_readout_name(batch_readout) << "\""
                   << ",\"sim_direct_rz\":" << (sim_direct_rz ? "true" : "false")
                   << ",\"sv_fp32\":" << (sv_fp32 ? "true" : "false")
                   << ",\"max_age\":" << pivot_max_age
                   << ",\"age_weight\":" << pivot_age_weight
                   << ",\"horizon\":" << pivot_horizon
                   << ",\"target_width\":" << target_width
                   << ",\"reorder_opt\":\"" << reorder_opt_name(reorder_opt) << "\""
                   << ",\"q_count\":" << result.q_count
                   << ",\"t_count\":" << result.t_count
                   << ",\"n_t\":" << result.n_t
                   << ",\"n_cs\":" << result.n_cs
                   << ",\"n_ccz\":" << result.n_ccz
                   << ",\"n_rot\":" << result.n_rot
                   << ",\"rus_cap\":" << rus_cap
                   << ",\"rus_failures\":" << result.rus_failures
                   << ",\"rus_failed_shots\":" << result.rus_failed_shots
                   << ",\"rus_failure_prob_bound\":" << std::scientific << std::setprecision(6) << rus_p_bound << std::fixed
                   << ",\"rus_exact_ok\":" << (result.rus_failures == 0 ? "true" : "false")
                   << ",\"live_probe\":" << result.live_probe
                   << ",\"sv_max_live\":" << result.sv_max_live
                   << ",\"compiled_depth\":" << result.compiled_depth
                   << ",\"compiled_hs\":" << result.compiled_hs
                   << ",\"compiled_cx\":" << result.compiled_cx
                   << ",\"num_measured\":" << result.num_measured
                   << ",\"offline_compile_ms\":" << std::setprecision(3) << offline_compile_ms
                   << ",\"shots_wall_s\":" << std::setprecision(6) << result.total_time_s;
                if (prebuilt && group_mode) {
                    const auto& g = prebuilt->group;
                    js << ",\"group_pass\":{\"magic_in\":" << g.magic_in
                       << ",\"magic_out\":" << g.magic_out
                       << ",\"n_early\":" << g.n_early
                       << ",\"n_completed\":" << g.n_completed
                       << ",\"cut_before\":" << g.cut_before
                       << ",\"cut_after\":" << g.cut_after
                       << ",\"area_before\":" << g.area_before
                       << ",\"area_after\":" << g.area_after
                       << ",\"fb_rounds_before\":" << g.fb_rounds_before
                       << ",\"fb_rounds_after\":" << g.fb_rounds_after << "}";
                }
                if (prebuilt && prebuilt->prepass.ran) {
                    const auto& pp = prebuilt->prepass;
                    js << ",\"prepass\":{\"mode\":\"" << json_escape(pp.mode) << "\""
                       << ",\"winner\":\"" << json_escape(pp.winner) << "\""
                       << ",\"q_in\":" << pp.q_in
                       << ",\"q_out\":" << pp.q_out
                       << ",\"ssa_splits\":" << pp.ssa_splits
                       << ",\"resynth_iters\":" << pp.resynth_iters
                       << ",\"resynth_subspace_subs\":" << pp.resynth_subspace_subs
                       << ",\"resynth_radical_clusters\":" << pp.resynth_radical_clusters
                       << ",\"resynth_clique_clusters\":" << pp.resynth_clique_clusters
                       << ",\"resynth_todd_clusters\":" << pp.resynth_todd_clusters
                       << ",\"candidates_tried\":" << pp.candidates_tried
                       << ",\"prepass_ms\":" << std::setprecision(3) << pp.prepass_ms << "}";
                }
                if (!out_b8_path.empty()) {
                    js << ",\"out_b8\":{\"path\":\"" << json_escape(out_b8_path) << "\""
                       << ",\"format\":\"b8\",\"bit_order\":\"measure_order_lsb0\""
                       << ",\"shots\":" << shots
                       << ",\"synthetic\":" << (dummy ? "true" : "false") << "}";
                }
                if (!null_backend) {
                    js << ",\"histogram\":{";
                    bool first_h = true;
                    for (const auto& [k, v] : result.histogram) {
                        if (!first_h) js << ",";
                        js << "\"" << json_escape(k) << "\":" << v;
                        first_h = false;
                    }
                    js << "}";
                }
                if (prof_adapter) {
                    js << ",\"latency_profile\":";
                    prof_adapter->write_json(js);
                }
                if (hw_adapter) {
                    js << ",\"hw_report\":";
                    hw_adapter->write_json(js, hw_ctrl_step_us(), hw_ctrl_step_source());
                }
                if (routed_adapter) {
                    js << ",\"routed_report\":";
                    routed_adapter->write_json(js, routed_host_ctrl_us(), routed_inc_rt());
                }
                if (noisy_adapter) {
                    js << ",\"noisy_report\":";
                    noisy_adapter->write_json(js);
                    js << ",\"noisy_exp_z\":" << std::setprecision(6) << noisy_exp_z
                       << ",\"noisy_stderr\":" << noisy_se;
                }
                if (ran_blast && want_blast_radius) {
                    js << ",\"blast_radius\":";
                    blast_rep.write_json(js);
                }
                if (mitigate_mode != "none" && noisy_adapter) {
                    js << ",\"mitigation\":{\"mode\":\"" << mitigate_mode << "\"";
                    if (mitigate_mode == "rem") {
                        js << ",\"noisy_exp_z\":" << std::setprecision(6) << rem_res.noisy_exp_z
                           << ",\"mitigated_exp_z\":" << rem_res.mitigated_exp_z
                           << ",\"active_frame_reads\":" << rem_res.active_frame_reads
                           << ",\"scale_factor\":" << rem_res.scale_factor
                           << ",\"variance_inflation\":" << rem_res.variance_inflation;
                    } else if (mitigate_mode == "protect-k") {
                        js << ",\"protect_k\":" << protect_k
                           << ",\"protected_count\":" << noise_cfg.protect_steps.size()
                           << ",\"mitigated_exp_z\":" << noisy_exp_z;
                    } else if (mitigate_mode == "zne") {
                        js << ",\"e1\":" << zne_res.e1 << ",\"e2\":" << zne_res.e2 << ",\"e3\":" << zne_res.e3
                           << ",\"linear\":" << zne_res.linear << ",\"linear_se\":" << zne_res.linear_se
                           << ",\"quadratic\":" << zne_res.quadratic << ",\"quadratic_se\":" << zne_res.quadratic_se;
                    } else if (mitigate_mode == "pec") {
                        js << ",\"exp_z\":" << pec_res.exp_z
                           << ",\"stderr\":" << pec_res.stderr_est
                           << ",\"mean_abs_weight\":" << pec_res.mean_abs_weight;
                    }
                    js << "}";
                }
                if (ro_ran && ro_res.method == "fallback" && result.live_probe >= 0) {
                    ro_res.w_sim = result.live_probe;
                    ro_res.w_ret = std::max(0, result.live_probe - 1);
                    ro_res.w_phys_held = result.live_probe;
                }
                append_ro_json(js);
                js << "}";
                write_json_file(js.str());
            }
            if (!want_report_only && !allow_rus_failure && result.rus_failures > 0) {
                if (reference) ref_adapter.report(out);
                if (profile_latency && prof_adapter) prof_adapter->report_line(out);
                if (routed_adapter) routed_adapter->print_summary(out, routed_host_ctrl_us(), routed_inc_rt());
                if (hw_report && hw_adapter) {
                    hw_adapter->print_table(out, hw_ctrl_step_us(), hw_ctrl_step_source());
                }
                return 2;
            }

        } else if (cap_live >= 0) {
            if (use_mbqc_set || max_magic >= 0 || free_gadgets)
                throw std::runtime_error("--cap cannot be combined with --mbqc, --max-magic "
                                         "or --free-gadgets (it deletes free gadgets itself)");
            cap::CapOptions o;
            o.cap = cap_live;
            o.backend = active_backend;
            o.adaptive = cap_adaptive;
            o.use_bennett = cap_bennett;
            o.opt_sampling = cap_opt_sampling;
            o.lower_physical_blocks = cap_lower_blocks;
            o.partial_reduce_blocks = cap_partial_reduce;
            o.complete_readouts = complete_readouts_set ? complete_readouts : 3;
            o.max_v = cap_max_v;
            o.max_leaves = cap_max_leaves;
            o.over_cap_budget = cap_over_cap;
            o.over_cap_max_l1 = cap_over_cap_l1;
            o.hw_cost.w_var = cap_w_var;
            o.hw_cost.w_cx = cap_w_cx;
            o.hw_cost.w_age = cap_w_age;
            o.hw_cost.w_fb = cap_w_fb;
            if (cap_hw_virt) {
                if (!cap_w_cx_set) o.hw_cost.w_cx = 0.15;
                if (!cap_w_age_set) o.hw_cost.w_age = 0.10;
                if (!cap_w_fb_set) o.hw_cost.w_fb = 0.25;
                if (routed_adapter) o.hw_cost.profile = &routed_adapter->profile();
            }
            o.precision = precision;
            o.confidence = confidence_level;
            o.seed = seed;
            o.num_threads = num_threads;
            o.greedy_order = greedy_order;
            o.rus_cap = rus_cap;
            o.readout_only_m1 = readout_only_m1;
            o.ro_max_states = ro_max_states;
            o.ro_force_sample = ro_force_sample;
            if (!cap_observables_path.empty()) {
                // Determine qubit count from normalized input circuit header.
                int n_q = 0;
                {
                    QuCirc qh(dir, circuit);
                    for (const auto& ln : qh.get_circuit_data()) {
                        if (ln.rfind("qreg ", 0) == 0) {
                            const auto b1 = ln.find('['), b2 = ln.find(']');
                            if (b1 != std::string::npos && b2 != std::string::npos && b2 > b1) {
                                n_q += parse_int_arg(ln.substr(b1 + 1, b2 - b1 - 1).c_str(), "qreg");
                            }
                        }
                    }
                }
                const auto obs_list = cap::load_observables_file(cap_observables_path, n_q);
                out << "=== Hybrid PBC Batch (Task 2), live-register cap ===\n"
                    << "Circuit: " << orig_input_path << "\n"
                    << "Cap: " << cap_live << "  Observables: " << obs_list.size()
                    << "  Precision: " << precision << " (prob; 2*eps=" << (2.0 * precision)
                    << " per <P>)  Confidence: " << confidence_level
                    << "  Seed: " << seed
                    << "  Threads: " << num_threads << "\n\n";
                const auto br = cap::hybrid_cap_batch(dir, circuit, obs_list, o);
                out << "QWC groups: " << br.n_groups
                    << "  Compiled samples: " << br.n_compiled
                    << "  Total shots: " << br.total_shots
                    << "  Live max: " << br.live_max
                    << "  Over cap: " << br.n_over_cap << "\n";
                if (null_backend) {
                    out << "Weighted sum: (omitted -- synthetic --null-backend dry run; no physical estimate)\n"
                        << "  Time: " << br.total_time_s << " s\n\n";
                } else {
                    out << std::fixed << std::setprecision(6)
                        << "Weighted sum: " << br.weighted_sum << " +/- " << br.weighted_stderr
                        << "  Time: " << br.total_time_s << " s\n\n";
                    for (const auto& ob : br.observables) {
                        out << "  " << ob.label << " [g" << ob.group_idx << "]: "
                            << ob.estimate << " +/- " << ob.stderr_est
                            << " (coeff=" << ob.coeff << ", shots=" << ob.shots << ")\n";
                    }
                }
                if (br.rus_failures > 0 || !br.rus_guarantee_valid) {
                    std::cerr << "WARNING: batch RUS failure/budget issue: rus_failures=" << br.rus_failures
                              << " failed_shots=" << br.rus_failed_shots
                              << " max_sys_error_bound=" << std::scientific << br.rus_max_sys_error_bound
                              << std::defaultfloat << " guarantee_valid=" << (br.rus_guarantee_valid ? "true" : "false") << "\n";
                }
                if (!json_out_path.empty()) {
                    if (!null_backend && (!std::isfinite(br.weighted_sum) || !std::isfinite(br.weighted_stderr)))
                        throw std::runtime_error("non-finite batch estimate");
                    std::ostringstream js;
                    js << std::fixed << std::setprecision(6)
                       << "{\"schema\":1,\"version\":\"" PBC_MINMEM_VERSION "\",\"task\":\"task2_batch\""
                       << ",\"backend\":\"" << (noisy_backend ? "noisy" : null_backend ? "null" : reference ? "reference" : "cpu") << "\""
                       << ",\"synthetic\":" << (null_backend ? "true" : "false")
                       << ",\"result_kind\":\"" << (null_backend ? "synthetic_profile" : (noisy_backend ? "noisy" : "physical")) << "\""
                       << ",\"circuit\":\"" << json_escape(orig_input_path) << "\""
                       << ",\"cap\":" << cap_live
                       << ",\"seed\":" << seed
                       << ",\"threads\":" << num_threads
                       << ",\"requested_precision\":" << precision
                       << ",\"requested_confidence\":" << confidence_level;
                    if (!null_backend && !noisy_backend && br.rus_guarantee_valid) {
                        js << ",\"precision\":" << precision
                           << ",\"confidence\":" << confidence_level;
                    }
                    js << ",\"n_groups\":" << br.n_groups
                       << ",\"n_compiled\":" << br.n_compiled
                       << ",\"total_shots\":" << br.total_shots
                       << ",\"live_max\":" << br.live_max
                       << ",\"n_over_cap\":" << br.n_over_cap
                       << ",\"max_l1_norm\":" << br.max_l1_norm
                       << ",\"rus_cap\":" << rus_cap
                       << ",\"rus_failures\":" << br.rus_failures
                       << ",\"rus_failed_shots\":" << br.rus_failed_shots
                       << ",\"rus_max_sys_error_bound\":" << std::scientific << br.rus_max_sys_error_bound << std::fixed
                       << ",\"rus_guarantee_valid\":" << (br.rus_guarantee_valid ? "true" : "false");
                    if (!null_backend) {
                        js << ",\"weighted_sum\":" << br.weighted_sum
                           << ",\"weighted_stderr\":" << br.weighted_stderr;
                    }
                    js << ",\"total_wall_s\":" << br.total_time_s
                       << ",\"observables\":[";
                    for (size_t i = 0; i < br.observables.size(); ++i) {
                        const auto& ob = br.observables[i];
                        if (!null_backend && (!std::isfinite(ob.estimate) || !std::isfinite(ob.stderr_est)))
                            throw std::runtime_error("non-finite observable estimate");
                        if (i) js << ",";
                        js << "{\"label\":\"" << json_escape(ob.label) << "\""
                           << ",\"coeff\":" << ob.coeff;
                        if (!null_backend) {
                            js << ",\"estimate\":" << ob.estimate
                               << ",\"stderr\":" << ob.stderr_est;
                        }
                        js << ",\"group_idx\":" << ob.group_idx
                           << ",\"shots\":" << ob.shots << "}";
                    }
                    js << "]";
                    if (prof_adapter) { js << ",\"latency_profile\":"; prof_adapter->write_json(js); }
                    if (hw_adapter) {
                        js << ",\"hw_report\":";
                        hw_adapter->write_json(js, hw_ctrl_step_us(), hw_ctrl_step_source());
                    }
                    if (routed_adapter) { js << ",\"routed_report\":"; routed_adapter->write_json(js, routed_host_ctrl_us(), routed_inc_rt()); }
                    if (noisy_adapter) { js << ",\"noisy_report\":"; noisy_adapter->write_json(js); }
                    js << "}";
                    write_json_file(js.str());
                }
                if (reference) ref_adapter.report(out);
                if (null_backend && !profile_latency) null_adapter.report(out);
                if (noisy_backend && noisy_adapter) noisy_adapter->print_summary(out);
                if (profile_latency && prof_adapter) prof_adapter->report_line(out);
                if (routed_adapter) routed_adapter->print_summary(out, routed_host_ctrl_us(), routed_inc_rt());
                if (hw_report && hw_adapter) {
                    hw_adapter->print_table(out, hw_ctrl_step_us(), hw_ctrl_step_source());
                }
                if (!null_backend && !allow_rus_failure && !br.rus_guarantee_valid) {
                    return 2;
                }
                return 0;
            }
            out << "=== Hybrid PBC (Task 2), live-register cap"
                << (cap_adaptive ? " [adaptive tree]" : "") << " ===\n"
                << "Circuit: " << orig_input_path << "\n"
                << "Cap: " << cap_live << " live magic qubits"
                << "  Precision: " << precision << "  Confidence: " << confidence_level
                << "  Seed: " << seed
                << "  Threads: " << num_threads << "\n\n";
            const cap::CapResult r = cap::hybrid_cap(dir, circuit, o);
            const bool has_multi = (r.n_cs_in + r.n_ccz_in > 0);
            out << (has_multi ? "Magic blocks (T/rz/CS/CCZ): "
                              : (r.n_rot_in > 0 ? "Single-axis gates (T/T\u2020 + rz): " : "T gates: "))
                << r.t_in << " input, " << r.t_opt << " after the T-count optimizer, "
                << r.n_deleted << " free (deleted with the readout), ";
            if (r.n_blocks_reduced > 0)
                out << r.n_blocks_reduced << " partially reduced (free subgroup -> 0 magic), ";
            out << r.t_red << " left";
            if (r.n_rot_red + r.n_cs_red + r.n_ccz_red > 0) {
                out << " (";
                bool first_tag = true;
                if (r.n_rot_red > 0) { out << r.n_rot_red << " rz"; first_tag = false; }
                if (r.n_cs_red > 0)  { out << (first_tag ? "" : ", ") << r.n_cs_red << " CS"; first_tag = false; }
                if (r.n_ccz_red > 0) { out << (first_tag ? "" : ", ") << r.n_ccz_red << " CCZ"; }
                out << ")";
            }
            out << "\n"
                << (r.n_blocks_reduced > 0
                        ? "Model register (partial-reduced, branch-tableau): "
                        : "Model register (every qubit read, reordered): ")
                << r.reg_base;
            if (r.used_adaptive) {
                out << " -> adaptive tree: " << r.adaptive_leaves << " leaves (E[W^2]="
                    << r.adaptive_ew2 << ", Lambda^2=" << (r.adaptive_l1_total * r.adaptive_l1_total)
                    << ", Z_loc=" << r.adaptive_l1_local << "), max depth "
                    << r.adaptive_max_depth << " (W_max=" << r.adaptive_w_max
                    << ", worst register: " << r.worst_reg << ")\n";
            } else {
                out << " -> virtual gadgets: " << r.V.size() << " (worst register: " << r.worst_reg
                    << (r.exact ? "" : ", conservative bound") << ")\n";
            }
            out << "Sample circuits compiled: " << r.n_compiled;
            if (r.n_blocks_lowered > 0)
                out << " (physical CS/CCZ lowered: " << r.n_blocks_lowered << ")";
            out << "; magic qubits per sample "
                << r.magic_min << ".." << r.magic_max << "; largest live register (all shots) "
                << r.live_max << (r.n_over_cap ? "  WARNING: " + std::to_string(r.n_over_cap) +
                                   " shot(s) above the cap" : std::string()) << "\n"
                << "\n=== Results ===\n";
            if (null_backend) {
                out << "Estimated probability: (omitted -- synthetic --null-backend dry run; no physical estimate or confidence guarantee)\n";
            } else {
                out << "Estimated probability: " << r.probability << "\n";
            }
            if (r.rus_max_ladders > 0 || r.rus_failures > 0) {
                out << "RUS cap: " << r.rus_cap_used
                    << "  Max ladders/shot: " << r.rus_max_ladders
                    << "  Failures: " << r.rus_failures
                    << "  Failed shots: " << r.rus_failed_shots << "/" << r.nr_samples
                    << "  Sys error bound: " << std::scientific << r.rus_sys_error_bound
                    << std::defaultfloat
                    << "  Guarantee valid: " << (r.rus_guarantee_valid ? "true" : "false") << "\n";
                if (!r.rus_guarantee_valid || r.rus_failures > 0) {
                    std::cerr << "WARNING: capped RUS failure/systematic-error notice: rus_failures="
                              << r.rus_failures << ", failed_shots=" << r.rus_failed_shots
                              << "/" << r.nr_samples << ", sys_error_bound="
                              << std::scientific << r.rus_sys_error_bound << std::defaultfloat
                              << (r.rus_guarantee_valid
                                      ? " (reserved inside precision budget)"
                                      : " (exceeds requested precision; confidence guarantee INVALID)")
                              << "\n";
                }
            }
            out << "Samples: " << r.nr_samples;
            if (r.used_adaptive && r.static_samples_ref > 0)
                out << " (vs static " << (cap_opt_sampling ? "ZS " : "Hoeffding ")
                    << r.static_samples_ref << ": "
                    << (static_cast<double>(r.static_samples_ref) / r.nr_samples) << "x fewer)";
            out << "\n"
                << (r.used_adaptive ? (cap_opt_sampling ? "Tree L1 norm (Z): " : "RMS weight (sqrt E[W^2]): ")
                                    : "L1 norm: ") << r.l1_norm << "\n"
                << "Time: " << r.total_time_s << " s\n";
            if (readout_only_m1) {
                out << "Readout-only m=1 (--readout-only-m1): method=" << r.ro_method
                    << "  eligible=" << (r.ro_eligible ? "true" : "false")
                    << "  used=" << (r.ro_used ? "true" : "false")
                    << "  exact_mean=" << (r.ro_exact_mean ? "true" : "false")
                    << "  leaves=" << r.ro_leaves_total
                    << "  fair_dropped=" << r.ro_fair_dropped
                    << "  w_sim_max=" << r.ro_w_sim_max
                    << "  baseline_fallback=" << (r.ro_baseline_fallback ? "true" : "false");
                if (r.ro_exact_mean) {
                    out << "  exact_mu_hex=(" << r.ro_exact_mu_a_hex << "," << r.ro_exact_mu_b_hex
                        << ",2^" << r.ro_exact_mu_exp2 << ")"
                        << "  fourier_peak=" << r.ro_fourier_peak_entries;
                }
                if (!r.ro_skip_reason.empty())
                    out << "  skip_reason=\"" << r.ro_skip_reason << "\"";
                out << "\n";
            }
            if (prof_adapter) prof_adapter->set_offline_compile_ms(r.plan_time_s * 1e3);
            if (!json_out_path.empty()) {
                std::ostringstream js;
                js << std::fixed << std::setprecision(6)
                   << "{\"schema\":1,\"version\":\"" PBC_MINMEM_VERSION "\",\"task\":\"task2_cap\""
                   << ",\"backend\":\"" << (noisy_backend ? "noisy" : null_backend ? "null" : reference ? "reference" : "cpu") << "\""
                   << ",\"synthetic\":" << (null_backend ? "true" : "false")
                   << ",\"result_kind\":\"" << (null_backend ? "synthetic_profile" : (noisy_backend ? "noisy" : "physical")) << "\""
                   << ",\"circuit\":\"" << json_escape(orig_input_path) << "\""
                   << ",\"cap\":" << cap_live
                   << ",\"adaptive_requested\":" << (cap_adaptive ? "true" : "false")
                   << ",\"used_adaptive\":" << (r.used_adaptive ? "true" : "false")
                   << ",\"opt_sampling\":" << (cap_opt_sampling ? "true" : "false")
                   << ",\"requested_precision\":" << precision
                   << ",\"requested_confidence\":" << confidence_level;
                if (!null_backend && !noisy_backend && r.rus_guarantee_valid) {
                    js << ",\"precision\":" << precision
                       << ",\"confidence\":" << confidence_level;
                }
                js << ",\"seed\":" << seed
                   << ",\"threads\":" << num_threads
                   << ",\"pivot_policy\":\"" << pivot_policy_name(pivot_policy) << "\""
                   << ",\"batch_readout\":\"" << batch_readout_name(batch_readout) << "\""
                   << ",\"max_age\":" << pivot_max_age
                   << ",\"age_weight\":" << pivot_age_weight
                   << ",\"horizon\":" << pivot_horizon
                   << ",\"t_in\":" << r.t_in
                   << ",\"t_opt\":" << r.t_opt
                   << ",\"t_red\":" << r.t_red
                   << ",\"reg_base\":" << r.reg_base
                   << ",\"worst_reg\":" << r.worst_reg
                   << ",\"live_max\":" << r.live_max
                   << ",\"n_over_cap\":" << r.n_over_cap
                   << ",\"n_compiled\":" << r.n_compiled
                   << ",\"samples\":" << r.nr_samples
                   << ",\"static_samples_ref\":" << r.static_samples_ref
                   << ",\"static_samples_ref_status\":\"" << json_escape(r.static_samples_ref_status) << "\""
                   << ",\"static_samples_ref_max_v\":" << r.static_samples_ref_max_v
                   << ",\"execution_method\":\"" << (r.ro_exact_mean ? "exact_fourier" : "sampled") << "\""
                   << ",\"l1_norm\":" << r.l1_norm
                   << ",\"rus_cap\":" << r.rus_cap_used
                   << ",\"rus_max_ladders\":" << r.rus_max_ladders
                   << ",\"rus_failures\":" << r.rus_failures
                   << ",\"rus_failed_shots\":" << r.rus_failed_shots
                   << ",\"rus_sys_error_bound\":" << std::scientific << r.rus_sys_error_bound << std::fixed
                   << ",\"rus_stat_precision\":" << r.rus_stat_precision
                   << ",\"rus_guarantee_valid\":" << (r.rus_guarantee_valid ? "true" : "false")
                   << ",\"over_cap_virtualized\":" << r.over_cap_virtualized
                   << ",\"hw_cost_before\":" << r.hw_cost_before
                   << ",\"hw_cost_after\":" << r.hw_cost_after;
                if (!null_backend) {
                    if (r.ro_exact_mean) {
                        js << std::setprecision(15)
                           << ",\"probability\":" << r.probability
                           << ",\"expectation_z\":" << (1.0 - 2.0 * r.probability)
                           << std::setprecision(6);
                    } else {
                        js << ",\"probability\":" << r.probability
                           << ",\"expectation_z\":" << (1.0 - 2.0 * r.probability);
                    }
                }
                js << ",\"offline_plan_ms\":" << std::setprecision(3) << (r.plan_time_s * 1e3)
                   << ",\"total_wall_s\":" << std::setprecision(6) << r.total_time_s;
                if (prof_adapter) {
                    js << ",\"latency_profile\":";
                    prof_adapter->write_json(js);
                }
                if (hw_adapter) {
                    js << ",\"hw_report\":";
                    hw_adapter->write_json(js, hw_ctrl_step_us(), hw_ctrl_step_source());
                }
                if (routed_adapter) {
                    js << ",\"routed_report\":";
                    routed_adapter->write_json(js, routed_host_ctrl_us(), routed_inc_rt());
                }
                if (noisy_adapter) {
                    js << ",\"noisy_report\":";
                    noisy_adapter->write_json(js);
                }
                if (readout_only_m1) {
                    js << ",\"readout_only_m1\":{\"used\":" << (r.ro_used ? "true" : "false")
                       << ",\"eligible\":" << (r.ro_eligible ? "true" : "false")
                       << ",\"method\":\"" << json_escape(r.ro_method) << "\""
                       << ",\"exact_mean\":" << (r.ro_exact_mean ? "true" : "false")
                       << ",\"skip_reason\":\"" << json_escape(r.ro_skip_reason) << "\""
                       << ",\"fair_dropped\":" << r.ro_fair_dropped
                       << ",\"w_sim_max\":" << r.ro_w_sim_max
                       << ",\"leaves_total\":" << r.ro_leaves_total
                       << ",\"fourier_peak_entries\":" << r.ro_fourier_peak_entries
                       << ",\"fourier_support\":" << r.ro_fourier_support
                       << ",\"baseline_fallback\":" << (r.ro_baseline_fallback ? "true" : "false");
                    if (r.ro_exact_mean) {
                        js << ",\"exact_mu_a_hex\":\"" << json_escape(r.ro_exact_mu_a_hex) << "\""
                           << ",\"exact_mu_b_hex\":\"" << json_escape(r.ro_exact_mu_b_hex) << "\""
                           << ",\"exact_mu_exp2\":" << r.ro_exact_mu_exp2;
                    }
                    js << "}";
                }
                js << "}";
                write_json_file(js.str());
            }
            if (!null_backend && !allow_rus_failure && !r.rus_guarantee_valid) {
                if (reference) ref_adapter.report(out);
                if (profile_latency && prof_adapter) prof_adapter->report_line(out);
                if (routed_adapter) routed_adapter->print_summary(out, routed_host_ctrl_us(), routed_inc_rt());
                if (hw_report && hw_adapter) {
                    hw_adapter->print_table(out, hw_ctrl_step_us(), hw_ctrl_step_source());
                }
                return 2;
            }
        } else { // task2 (--vq / --max-magic)
            out << "=== Hybrid PBC (Task 2) ===\n"
                << "Circuit: " << orig_input_path << "\n"
                << (max_magic >= 0 ? "Max physical magic qubits: " + std::to_string(max_magic)
                                   : "Virtual qubits: " + std::to_string(virtual_qubits))
                << "  Precision: " << precision
                << "  Confidence: " << confidence_level
                << "  Seed: " << seed
                << "  Greedy order: " << greedy_order
                << "  Threads: " << num_threads
                << (use_mbqc ? "  [MBQC]" : "") << "\n\n";

            if (rank_cap > 0) throw std::invalid_argument("--group-rank-cap is a Task 1 option");
            QuCirc::free_gadgets_default() = free_gadgets;
            if (group_mode)
                out << "Note: --merge-commuting / --free-groups / --two-sided / --reorder are Task 1 only "
                    << "(ignored here)\n\n";
            MsiResult pre_msi;
            const MsiResult* prebuilt = nullptr;
            if (free_gadgets) {
                QuCircT2 qc(dir, circuit, virtual_qubits, max_magic);
                try {
                    pre_msi = qc.msi_circuit(dir, msi_name, false);
                    prebuilt = &pre_msi;
                    const MsiResult& msi = pre_msi;
                    out << "Free gadgets (--free-gadgets): ";
                    if (!msi.free_skip.empty())
                        out << "pass skipped: " << msi.free_skip << "\n\n";
                    else
                        out << msi.free_pass << " T-type gadget(s) deleted before choosing "
                            << "virtual gadgets; " << msi.n_virtual_qubits << " virtual, "
                            << msi.t_count - msi.n_virtual_qubits << " physical magic qubits\n\n";
                } catch (const std::exception&) {
                    // reported by the run below
                }
            }
            HybridPbcResult result = use_mbqc
                ? hybrid_pbc_mbqc_prebuilt(dir, circuit, msi_name, resources_name,
                                           greedy_order, virtual_qubits, precision,
                                           confidence_level, seed, num_threads,
                                           false, max_magic, prebuilt)
                : hybrid_pbc_prebuilt(dir, circuit, msi_name, resources_name,
                                      greedy_order, virtual_qubits, precision,
                                      confidence_level, seed, num_threads,
                                      false, max_magic, prebuilt);

            out << "\n=== Results ===\n"
                << "Estimated probability: " << result.probability << "\n"
                << "Samples: " << result.nr_samples << "\n"
                << "L1 norm: " << result.l1_norm << "\n"
                << "Time: " << result.total_time_s << " s\n";
            if (!json_out_path.empty()) {
                std::ostringstream js;
                js << std::fixed << std::setprecision(6)
                   << "{\"schema\":1,\"version\":\"" PBC_MINMEM_VERSION "\",\"task\":\"task2_vq\""
                   << ",\"backend\":\"cpu\""
                   << ",\"synthetic\":false,\"result_kind\":\"physical\""
                   << ",\"circuit\":\"" << json_escape(orig_input_path) << "\""
                   << ",\"virtual_qubits\":" << virtual_qubits
                   << ",\"max_magic\":" << max_magic
                   << ",\"precision\":" << precision
                   << ",\"confidence\":" << confidence_level
                   << ",\"seed\":" << seed
                   << ",\"threads\":" << num_threads
                   << ",\"samples\":" << result.nr_samples
                   << ",\"l1_norm\":" << result.l1_norm
                   << ",\"probability\":" << result.probability
                   << ",\"expectation_z\":" << (1.0 - 2.0 * result.probability)
                   << ",\"total_wall_s\":" << result.total_time_s << "}";
                write_json_file(js.str());
            }
        }

        if (reference) ref_adapter.report(out);
        if (null_backend && !profile_latency) null_adapter.report(out);
        if (noisy_backend && noisy_adapter) noisy_adapter->print_summary(out);
        if (profile_latency && prof_adapter) prof_adapter->report_line(out);
        if (routed_adapter) routed_adapter->print_summary(out, routed_host_ctrl_us(), routed_inc_rt());
        if (hw_report && hw_adapter) {
            hw_adapter->print_table(out, hw_ctrl_step_us(), hw_ctrl_step_source());
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
