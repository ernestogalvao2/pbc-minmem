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

#include "graph_pbc.h"
#include "hybrid_cap.h"
#include "lc_optimizer.h"
#include "nf_tree.h"
#include "onewqc.h"
#include "pbc_compiler.h"
#include "rot_reduce.h"

#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <unistd.h>

namespace {
struct ScopedScratchDir {
    std::filesystem::path path;
    bool active = false;
    std::filesystem::path create() {
        static std::atomic<uint64_t> seq{0};
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto id = seq.fetch_add(1, std::memory_order_relaxed);
        path = std::filesystem::temp_directory_path() /
               ("pbc_minmem_" + std::to_string(getpid()) + "_" +
                std::to_string(ns) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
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
}  // namespace

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(static_cast<char>(c)); break;
        }
    }
    return out;
}

static void print_usage(const char* prog) {
    std::cerr
        << "PBC-MinMem — Pauli-Based Computation compiler and simulator\n"
        << "  (C++ port of Peres & Galvao, Quantum 7, 1126 (2023))\n\n"
        << "Usage:\n"
        << "  " << prog << " --task1 <dir> <circuit> [options]\n"
        << "  " << prog << " --task1 <circuit.qasm> [options]    (auto scratch dir)\n"
        << "  " << prog << " --task2 <dir> <circuit> [options]\n"
        << "  " << prog << " --task2 <circuit.qasm> [options]    (auto scratch dir)\n\n"
        << "Arguments:\n"
        << "  <dir>           Directory containing the input .qasm file\n"
        << "  <circuit>       Name of the .qasm file (without extension)\n"
        << "  <circuit.qasm>  Path to a .qasm file (runs in a temp dir cleaned up on exit)\n\n"
        << "Task 1 options (PBC compilation + simulation):\n"
        << "  --shots N          Number of shots (default: 1024)\n"
        << "  --paths N          Paths to file / greedy paths (default: 0)\n"
        << "  --dummy            Use coin-flip instead of statevector sim\n"
        << "  --greedy-order N   Greedy optimizer order (default: -1 = off)\n"
        << "  --seed N           RNG seed (default: 0 = random)\n"
        << "  --threads N        Number of threads (default: 1)\n"
        << "  --h-gadget         Gadgetize internal H gates for larger phase poly regions\n"
        << "  --mbqc             Use MBQC tableau pipeline (incremental CliffordTableau)\n"
        << "  --o1               Use O1-order tableau pipeline + Theorem 1 weight recording\n"
        << "  --lc [N]           LC pre-optimisation (implies --o1). N = max LC iterations (default: 1000)\n"
        << "  --precompile ORDER 1WQC pre-compilation (ORDER: o1, o2, o3)\n"
        << "  --rus-cap K        Max rungs of a repeat-until-success ladder for rz/p/u1 with a\n"
        << "                     non-dyadic angle (default 20; string and --mbqc pipelines)\n"
        << "  --allow-rus-failure\n"
        << "                     Exit 0 instead of 2 on physical runs when bounded RUS ladders\n"
        << "                     incur failures or eps_sys >= precision\n"
        << "  --free-gadgets     Delete free T/T\u2020 gadgets before compiling (normal-form\n"
        << "                     theory of arXiv:2610.30315; output law unchanged); Task 1 also\n"
        << "                     reduces CS/CCZ blocks with a free qubit to Clifford + Z\n"
        << "                     measurement.  No rotations (use --free-groups).  Any Task 1\n"
        << "                     pipeline; Task 2: T/T\u2020\n"
        << "                     only, before the virtual gadgets are chosen\n"
        << "  --merge-commuting  Merge T/T\u2020 gates whose rotation-frame axes are equal up to\n"
        << "                     sign, after moving each back past commuting gates (unitary;\n"
        << "                     Task 1, any pipeline)\n"
        << "  --free-groups      --merge-commuting, then reduce every group of commuting T/T\u2020\n"
        << "                     and every CS/CCZ block by its free subgroup: free parts measured\n"
        << "                     with auxiliary qubits, the rest restricted to the outcome\n"
        << "                     (classically controlled Clifford), all-free gates deleted;\n"
        << "                     iterated.  Rotations rz/p/u1 (generic angle): deleted if\n"
        << "                     free, else kept.  Output law unchanged.  Task 1 only;\n"
        << "                     supersedes --free-gadgets\n"
        << "  --two-sided        --free-groups, then measure early every product of readouts\n"
        << "                     that commutes with all magic gates still to come (auxiliary\n"
        << "                     qubits).  The live magic register is then bounded by the gates\n"
        << "                     done and by the gates to come (about half as large when there\n"
        << "                     are fewer T gates than twice the qubits).  Output law\n"
        << "                     unchanged.  Task 1 only\n"
        << "  --reorder          --two-sided, after putting the magic gates in a new order\n"
        << "                     (only gates whose Paulis commute are exchanged) chosen to\n"
        << "                     lower the live magic register; kept only if the predicted\n"
        << "                     register drops.  Output law unchanged.  Task 1 only\n"
        << "  --complete-readouts [off|z|xyz|joint]\n"
        << "                     Complete partial readouts (m < n) with a commuting stabilizer\n"
        << "                     basis on unread qubits AFTER free-group closure, for early\n"
        << "                     readouts and --reorder (bare flag = xyz; Task 1 default: off).\n"
        << "                     'joint' runs Paper 1 Thm 3.2 optimal joint completion, achieving\n"
        << "                     floor((t+m)/3)+1 (and floor((g+m)/3)+b_max for blocks). Default\n"
        << "                     for Task 2 --cap (use 'z' for legacy Z completion).\n"
        << "  --group-rank-cap K Largest rank of a group of commuting T gates for the four\n"
        << "                     flags above (default 12, 1..63).  A larger value lets a whole\n"
        << "                     layer of commuting rotations on more qubits form one group\n"
        << "  --nf-tree          Write the normal-form PBC tree (reference branch, types,\n"
        << "                     branchers, adaptive layers) to <dir>/output/NF_tree.txt\n"
        << "  --sv-mode M        Statevector representation of the magic register (default and\n"
        << "                     --mbqc pipelines): auto (= compressed, exponential in peak live width)\n"
        << "                     eager (inherited, 2^t), lazy, compressed\n"
        << "  --msi-name NAME    MSI output file name (default: MSI)\n"
        << "  --output-name NAME Output file name (default: Compilation_data)\n"
        << "  --resources-name N Resources file name (default: Resources_data)\n\n"
        << "Task 2 options (hybrid PBC):\n"
        << "  --vq N             Number of virtual gadgets, first in circuit order\n"
        << "                     (= virtual qubits for Clifford+T input)\n"
        << "  --max-magic M      Instead: virtualize the gadgets that leave <= M physical\n"
        << "                     magic qubits with the fewest samples (exact minimum)\n"
        << "  --cap C            [cap] Instead: virtualize T/T\u2020, rz(theta), CS/CS\u2020, CCZ/CCX gadgets\n"
        << "                     until EVERY sample's live magic register is <= C (gate-level\n"
        << "                     sampling; every sample is compiled in the order the selection assumed)\n"
        << "  --adaptive         [cap] Use adaptive decision-tree virtualization\n"
        << "                     (Bernstein sample count; falls back to static if no fewer samples)\n"
        << "  --bennett          [cap --adaptive] Tighten Bernstein to Bennett inequality\n"
        << "  --opt-sampling     [cap] Optimal subtree-l1 importance sampling (Lambda^2 <= E[W^2]) + Zubkov-Serov Binomial bound\n"
        << "  --hw-virt          [cap] Enable hardware-aware virtualization cost J(V) (links --hw-profile/--target-arch)\n"
        << "  --w-cx F           [cap] Routing/CX cost weight in J(V)\n"
        << "  --w-age F          [cap] Age/T2 risk weight in J(V)\n"
        << "  --w-fb F           [cap] Feedback DAG depth weight in J(V)\n"
        << "  --w-var F          [cap] Variance log(l1^2) weight in J(V) (default: 1.0)\n"
        << "  --over-cap K       [cap] Allow up to K noise-driven virtualizations when reg_base <= cap\n"
        << "  --over-cap-l1 F    [cap] Max L1 multiplier for --over-cap (default: 2.5)\n"
        << "  --max-v N          [cap] Max virtualized gates / tree depth (1..48, default: 16)\n"
        << "  --max-leaves N     [cap] Max adaptive tree leaves (1..262144, default: 4096)\n"
        << "  --observables FILE [cap] Batch multi-observable Task 2 (QWC grouping + shared shot pool)\n"
        << "  --no-lower-blocks  [cap] Keep unvirtualized CS/CCZ blocks monolithic instead of\n"
        << "                     lowering them to diagonal 3-T/7-T when that lowers live register\n"
        << "  --no-partial-reduce [cap] Disable partial free-subgroup reduction of CS/CCZ blocks\n"
        << "  --precision F      Maximum additive error (Hoeffding epsilon; default: 0.01)\n"
        << "  --confidence F     Confidence level (default: 0.99)\n"
        << "  --greedy-order N   Greedy optimizer order (default: -1 = off)\n"
        << "  --seed N           RNG seed (default: 0 = random)\n"
        << "  --threads N        Number of threads (default: 1)\n"
        << "  --msi-name NAME    MSI output file name (default: MSI)\n"
        << "  --resources-name N Resources file name (default: Resources_data)\n\n"
        << "Controller, lifetime, and profiling options (Task 1 --mbqc or Task 2 --cap):\n"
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
        << "  --blast-radius           Profile per-read feedback blast radius (feedback vs frame-only)\n"
        << "  --mitigate M             PBC-native mitigation: none|rem|protect-k|zne|pec\n"
        << "  --protect-k K            Top-K feedback reads for --mitigate protect-k (default: 3)\n"
        << "  --profile-latency        Measure offline compile, inter-step classical latency, and qubit lifetimes\n"
        << "  --hw-report              Print/emit 5-platform timing & MaxAge/T2 scorecard (single pass)\n"
        << "  --pivot-policy P         Pivot qubit retirement: newest|lifo (default), oldest|fifo,\n"
        << "                           deadline, weighted, lookahead, or hw-aware\n"
        << "  --max-age K              Age threshold for --pivot-policy deadline (0 = unlimited)\n"
        << "  --age-weight L           Age weight lambda for --pivot-policy weighted (default: 1.0)\n"
        << "  --horizon H              Lookahead horizon 1..3 for --pivot-policy lookahead (default: 2)\n"
        << "  --hw-profile FILE        Load declarative device topology/calibration JSON profile\n"
        << "  --target-arch ARCH       Preset profile & defaults: ion-qccd|neutral-atom|sc-heavyhex|ftqc-lattice\n"
        << "  --target-width W         With --task1 --reorder, allow peak live register up to W\n"
        << "  --opt OBJ                With --task1 --reorder: width|area|max-age|cx|feedback-depth\n"
        << "  --min-area               With --reorder, accept equal-peak orders with smaller qubit-step area\n"
        << "  --trace-shot FILE        Write shot-0 prepare/measure_release stream as JSONL\n"
        << "  --json FILE              Write structured JSON summary to FILE ('-' for stdout)\n"
        << "  --scratch                Copy input into an auto-cleaned temporary working directory\n"
        << "  --work-dir DIR           Copy input into DIR and write intermediate files there\n\n"
        << "Examples:\n"
        << "  " << prog << " --task1 circuits/ToyExample1/ Toy1-input --shots 2048\n"
        << "  " << prog << " --task2 circuits/ToyExample2/ Toy2-input-hybrid --vq 1\n";
}

static bool match(const char* arg, const char* flag) {
    return std::strcmp(arg, flag) == 0;
}

int main(int argc, char* argv[]) {
    if (argc == 2 && match(argv[1], "--help")) {
        print_usage(argv[0]);
        return 0;
    }
    if (argc < 3) {
        print_usage(argv[0]);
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
    std::string hw_profile_path;
    std::string target_arch;
    bool pivot_policy_set = false;
    bool opt_set = false;
    bool lower_blocks_set = false;
    bool min_area = false;
    bool use_scratch = false;
    std::string work_dir_arg;
    PivotPolicy pivot_policy = PivotPolicy::Newest;
    int pivot_max_age = 0;
    double pivot_age_weight = 1.0;
    int pivot_horizon = 2;
    int target_width = -1;
    ReorderOpt reorder_opt = ReorderOpt::Width;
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
    int cap_live = -1;           // [cap] --cap C (Task 2): live-register budget
    bool cap_adaptive = false;   // [Theorem thm:adaptive] --adaptive decision tree
    bool cap_bennett = false;    // --bennett tighter concentration bound
    bool cap_opt_sampling = false; // --opt-sampling optimal subtree-l1 IS + Zubkov-Serov Binomial bound
    bool cap_hw_virt = false;
    double cap_w_cx = 0.0, cap_w_age = 0.0, cap_w_fb = 0.0, cap_w_var = 1.0;
    bool cap_hw_weights_set = false;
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
    bool use_precompile = false;
    bool use_h_gadget = false;
    int rus_cap = 20;   // [M5]
    bool allow_rus_failure = false;
    SvMode sv_mode = SvMode::Auto;   // [#2]
    bool use_mbqc = false;
    bool free_gadgets = false;   // [2b]
    bool nf_tree = false;        // [2b]
    int group_mode = 0;          // [2b P2] 1 = --merge-commuting, 2 = --free-groups, 3 = --two-sided, 4 = --reorder
    int complete_readouts = 0;   // [Avenue 2] 0 = off, 1 = z, 2 = xyz, 3 = joint
    bool complete_readouts_set = false;
    bool cap_lower_blocks = true; // [B6b] lower physical CS/CCZ blocks when S_mid+1 < S(A)+k
    bool cap_partial_reduce = true; // [C10] partial free-subgroup reduction of CS/CCZ blocks
    int rank_cap = -1;           // [review 2026-12-05, P1.1] --group-rank-cap K (-1: default 12)
    bool use_o1   = false;
    bool use_lc   = false;
    int  lc_max_iter = 1000;
    ProcessingOrder precomp_order = ProcessingOrder::O1;

    // Parse task flag
    if (match(argv[1], "--task1")) {
        task1 = true;
    } else if (match(argv[1], "--task2")) {
        // task1 stays false → task2 path
    } else {
        std::cerr << "Error: first argument must be --task1 or --task2\n\n";
        print_usage(argv[0]);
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
            print_usage(argv[0]);
            return 1;
        }
        dir = argv[2];
        circuit = argv[3];
        if (!dir.empty() && dir.back() != '/') dir += '/';
        orig_input_path = dir + circuit + ".qasm";
    }

    // Parse optional flags
    for (int i = opt_start; i < argc; ++i) {
        if (match(argv[i], "--reference-backend")) {
            reference = true;
        } else if (match(argv[i], "--null-backend")) {
            null_backend = true;
        } else if (match(argv[i], "--noisy-backend")) {
            noisy_backend = true;
        } else if (match(argv[i], "--noise-preset") && i + 1 < argc) {
            noise_preset = argv[++i];
        } else if (match(argv[i], "--noise-only") && i + 1 < argc) {
            noise_only = argv[++i];
        } else if (match(argv[i], "--eps-1q") && i + 1 < argc) {
            ov_eps_1q = std::atof(argv[++i]);
        } else if (match(argv[i], "--eps-2q") && i + 1 < argc) {
            ov_eps_2q = std::atof(argv[++i]);
        } else if (match(argv[i], "--eps-ro") && i + 1 < argc) {
            ov_eps_ro = std::atof(argv[++i]);
        } else if (match(argv[i], "--t1-us") && i + 1 < argc) {
            ov_t1_us = std::atof(argv[++i]);
        } else if (match(argv[i], "--t2-us") && i + 1 < argc) {
            ov_t2_us = std::atof(argv[++i]);
        } else if (match(argv[i], "--idle-scale") && i + 1 < argc) {
            ov_idle_scale = std::atof(argv[++i]);
        } else if (match(argv[i], "--blast-radius")) {
            want_blast_radius = true;
        } else if (match(argv[i], "--mitigate") && i + 1 < argc) {
            mitigate_mode = argv[++i];
        } else if (match(argv[i], "--protect-k") && i + 1 < argc) {
            protect_k = std::atoi(argv[++i]);
        } else if (match(argv[i], "--profile-latency")) {
            profile_latency = true;
        } else if (match(argv[i], "--hw-report")) {
            hw_report = true;
        } else if (match(argv[i], "--hw-profile") && i + 1 < argc) {
            hw_profile_path = argv[++i];
        } else if (match(argv[i], "--target-arch") && i + 1 < argc) {
            target_arch = argv[++i];
        } else if (match(argv[i], "--scratch")) {
            use_scratch = true;
        } else if (match(argv[i], "--work-dir") && i + 1 < argc) {
            work_dir_arg = argv[++i];
            use_scratch = false;
        } else if (match(argv[i], "--min-area")) {
            min_area = true;
        } else if (match(argv[i], "--pivot-policy") && i + 1 < argc) {
            try {
                pivot_policy = parse_pivot_policy(argv[++i]);
                pivot_policy_set = true;
            } catch (const std::exception& e) {
                std::cerr << "Error: " << e.what() << "\n";
                return 1;
            }
        } else if (match(argv[i], "--max-age") && i + 1 < argc) {
            pivot_max_age = std::atoi(argv[++i]);
        } else if (match(argv[i], "--age-weight") && i + 1 < argc) {
            pivot_age_weight = std::atof(argv[++i]);
        } else if (match(argv[i], "--horizon") && i + 1 < argc) {
            pivot_horizon = std::atoi(argv[++i]);
        } else if (match(argv[i], "--target-width") && i + 1 < argc) {
            target_width = std::atoi(argv[++i]);
        } else if (match(argv[i], "--opt") && i + 1 < argc) {
            try {
                reorder_opt = parse_reorder_opt(argv[++i]);
                opt_set = true;
            } catch (const std::exception& e) {
                std::cerr << "Error: " << e.what() << "\n";
                return 1;
            }
        } else if (match(argv[i], "--trace-shot") && i + 1 < argc) {
            trace_shot_path = argv[++i];
        } else if (match(argv[i], "--json") && i + 1 < argc) {
            json_out_path = argv[++i];
        } else if (match(argv[i], "--shots") && i + 1 < argc) {
            shots = std::atoi(argv[++i]);
        } else if (match(argv[i], "--paths") && i + 1 < argc) {
            paths_to_file = std::atoi(argv[++i]);
        } else if (match(argv[i], "--dummy")) {
            dummy = true;
        } else if (match(argv[i], "--greedy-order") && i + 1 < argc) {
            greedy_order = std::atoi(argv[++i]);
        } else if (match(argv[i], "--seed") && i + 1 < argc) {
            seed = static_cast<unsigned>(std::atoi(argv[++i]));
        } else if (match(argv[i], "--threads") && i + 1 < argc) {
            num_threads = std::atoi(argv[++i]);
        } else if (match(argv[i], "--h-gadget")) {
            use_h_gadget = true;
        } else if (match(argv[i], "--free-gadgets")) {
            free_gadgets = true;
        } else if (match(argv[i], "--nf-tree")) {
            nf_tree = true;
        } else if (match(argv[i], "--merge-commuting")) {
            group_mode = std::max(group_mode, 1);
        } else if (match(argv[i], "--free-groups")) {
            group_mode = std::max(group_mode, 2);
        } else if (match(argv[i], "--two-sided")) {
            // [review 2026-12-05, bug 5] max(), as the two flags above: "--reorder --two-sided"
            // used to end in mode 3 (the later, weaker flag overwrote the stronger one).
            group_mode = std::max(group_mode, 3);
        } else if (match(argv[i], "--reorder")) {          // [reorder, 2026-12-04]
            group_mode = std::max(group_mode, 4);
        } else if (match(argv[i], "--complete-readouts")) { // [Avenue 2]
            complete_readouts_set = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                std::string m = argv[++i];
                if (m == "off" || m == "0") complete_readouts = 0;
                else if (m == "z" || m == "Z" || m == "1") complete_readouts = 1;
                else if (m == "xyz" || m == "XYZ" || m == "2") complete_readouts = 2;
                else if (m == "joint" || m == "JOINT" || m == "3") complete_readouts = 3;
                else {
                    std::cerr << "Error: --complete-readouts must be off, z, xyz, or joint\n";
                    return 1;
                }
            } else {
                complete_readouts = 2;
            }
        } else if (match(argv[i], "--group-rank-cap") && i + 1 < argc) {   // [review, P1.1]
            rank_cap = std::atoi(argv[++i]);
            if (rank_cap < 1 || rank_cap > 63) {
                std::cerr << "Error: --group-rank-cap must be between 1 and 63\n";
                return 1;
            }
        } else if (match(argv[i], "--mbqc")) {
            use_mbqc = true;
        } else if (match(argv[i], "--o1")) {
            use_o1 = true;
        } else if (match(argv[i], "--lc")) {
            use_lc = true;
            use_o1 = true;  // LC implies O1
            // Optional integer argument for max LC iterations.
            if (i + 1 < argc && argv[i+1][0] != '-') {
                lc_max_iter = std::atoi(argv[++i]);
            }
        } else if (match(argv[i], "--precompile") && i + 1 < argc) {
            use_precompile = true;
            std::string o = argv[++i];
            if (o == "o1" || o == "O1") precomp_order = ProcessingOrder::O1;
            else if (o == "o2" || o == "O2") precomp_order = ProcessingOrder::O2;
            else if (o == "o3" || o == "O3") precomp_order = ProcessingOrder::O3;
            else {
                std::cerr << "Error: --precompile must be o1, o2, or o3\n";
                return 1;
            }
        } else if (match(argv[i], "--vq") && i + 1 < argc) {
            vq_given = true;
            virtual_qubits = std::atoi(argv[++i]);
        } else if (match(argv[i], "--rus-cap") && i + 1 < argc) {
            rus_cap = std::atoi(argv[++i]);
            if (rus_cap < 1 || rus_cap > 52) {             // [B2 fix]
                std::cerr << "Error: --rus-cap must be between 1 and 52\n";
                return 1;
            }
        } else if (match(argv[i], "--allow-rus-failure")) {
            allow_rus_failure = true;
        } else if (match(argv[i], "--sv-mode") && i + 1 < argc) {
            try {
                sv_mode = parse_sv_mode(argv[++i]);
            } catch (const std::exception& e) {
                std::cerr << "Error: " << e.what() << "\n";
                return 1;
            }
        } else if (match(argv[i], "--max-magic") && i + 1 < argc) {
            max_magic = std::atoi(argv[++i]);
        } else if (match(argv[i], "--cap") && i + 1 < argc) {      // [cap]
            const char* first = argv[++i];
            const char* last = first + std::strlen(first);
            const auto parsed = std::from_chars(first, last, cap_live);
            if (parsed.ec != std::errc{} || parsed.ptr != last || cap_live < 0 || task1) {
                std::cerr << "Error: --cap needs a nonnegative integer in Task 2\n";
                return 1;
            }
        } else if (match(argv[i], "--adaptive")) {
            cap_adaptive = true;
        } else if (match(argv[i], "--bennett")) {
            cap_bennett = true;
        } else if (match(argv[i], "--opt-sampling")) {
            cap_opt_sampling = true;
        } else if (match(argv[i], "--hw-virt")) {
            cap_hw_virt = true;
        } else if (match(argv[i], "--w-cx") && i + 1 < argc) {
            cap_w_cx = std::atof(argv[++i]); cap_hw_weights_set = true; cap_hw_virt = true;
        } else if (match(argv[i], "--w-age") && i + 1 < argc) {
            cap_w_age = std::atof(argv[++i]); cap_hw_weights_set = true; cap_hw_virt = true;
        } else if (match(argv[i], "--w-fb") && i + 1 < argc) {
            cap_w_fb = std::atof(argv[++i]); cap_hw_weights_set = true; cap_hw_virt = true;
        } else if (match(argv[i], "--w-var") && i + 1 < argc) {
            cap_w_var = std::atof(argv[++i]); cap_hw_weights_set = true;
        } else if (match(argv[i], "--over-cap") && i + 1 < argc) {
            cap_over_cap = std::atoi(argv[++i]);
        } else if (match(argv[i], "--over-cap-l1") && i + 1 < argc) {
            cap_over_cap_l1 = std::atof(argv[++i]);
        } else if (match(argv[i], "--max-v") && i + 1 < argc) {
            cap_max_v = std::atoi(argv[++i]);
        } else if (match(argv[i], "--max-leaves") && i + 1 < argc) {
            cap_max_leaves = std::atoi(argv[++i]);
        } else if (match(argv[i], "--observables") && i + 1 < argc) {
            cap_observables_path = argv[++i];
        } else if (match(argv[i], "--no-lower-blocks")) {
            cap_lower_blocks = false;
            lower_blocks_set = true;
        } else if (match(argv[i], "--no-partial-reduce")) {
            cap_partial_reduce = false;
        } else if (match(argv[i], "--precision") && i + 1 < argc) {
            precision = std::atof(argv[++i]);
        } else if (match(argv[i], "--confidence") && i + 1 < argc) {
            confidence_level = std::atof(argv[++i]);
        } else if (match(argv[i], "--msi-name") && i + 1 < argc) {
            msi_name = argv[++i];
        } else if (match(argv[i], "--output-name") && i + 1 < argc) {
            output_name = argv[++i];
        } else if (match(argv[i], "--resources-name") && i + 1 < argc) {
            resources_name = argv[++i];
        } else {
            std::cerr << "Error: unknown option '" << argv[i] << "'\n\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    ScopedScratchDir scratch_guard;
    try {
        if ((cap_adaptive || cap_bennett || cap_opt_sampling || cap_hw_virt || cap_over_cap > 0 ||
             !cap_observables_path.empty() || !cap_lower_blocks || !cap_partial_reduce) && cap_live < 0)
            throw std::invalid_argument("capped sampling options require --task2 --cap");
        if (cap_max_v < 1 || cap_max_v > 48)
            throw std::invalid_argument("--max-v must be between 1 and 48");
        if (cap_max_leaves < 1 || cap_max_leaves > 262144)
            throw std::invalid_argument("--max-leaves must be between 1 and 262144");
        if (cap_over_cap < 0)
            throw std::invalid_argument("--over-cap must be >= 0");
        if (cap_live >= 0 && complete_readouts_set && complete_readouts != 1 && complete_readouts != 3)
            throw std::invalid_argument("--cap supports --complete-readouts joint (default) or z");
        if (cap_live >= 0 && (dummy || group_mode || rank_cap != -1 ||
                               use_o1 || use_precompile || nf_tree || sv_mode == SvMode::Eager ||
                               sv_mode == SvMode::Lazy))
            throw std::invalid_argument("--cap uses its own compressed tableau pipeline and reduction settings");
        if (cap_live >= 0 && vq_given)
            throw std::invalid_argument("--cap and --vq are alternative budgets");
        if (want_blast_radius || mitigate_mode != "none") {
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
        if (noisy_backend && task1 && !use_mbqc && !use_o1 && !use_lc && !use_precompile && !use_h_gadget) {
            use_mbqc = true;
        }
        if (min_area && (!task1 || group_mode < 4))
            throw std::invalid_argument("--min-area requires --task1 --reorder");
        if ((target_width >= 0 || reorder_opt != ReorderOpt::Width) && (!task1 || group_mode < 4))
            throw std::invalid_argument("--target-width and --opt require --task1 --reorder");
        if (pivot_max_age < 0)
            throw std::invalid_argument("--max-age must be >= 0");
        if (pivot_age_weight < 0.0)
            throw std::invalid_argument("--age-weight must be >= 0");
        if (pivot_horizon < 1 || pivot_horizon > 3)
            throw std::invalid_argument("--horizon must be between 1 and 3");
        if (hw_report) {
            profile_latency = true;
            if (task1 && !use_mbqc && !use_o1 && !use_lc && !use_precompile && !use_h_gadget && !dummy) {
                use_mbqc = true;
            }
        }
        const bool want_routed = !hw_profile_path.empty() || !target_arch.empty();
        hw::DeviceProfile dev_profile;
        if (want_routed) {
            dev_profile = !hw_profile_path.empty()
                ? hw::load_device_profile_json(hw_profile_path)
                : hw::preset_device_profile(target_arch);
            const std::string eff_arch = !target_arch.empty()
                ? hw::detail_hw::to_lower(target_arch)
                : hw::detail_hw::to_lower(dev_profile.arch_preset);
            if (eff_arch == "ion-qccd") {
                if (!pivot_policy_set) { pivot_policy = PivotPolicy::Weighted; pivot_age_weight = 0.5; }
                if (!lower_blocks_set && cap_live >= 0) cap_lower_blocks = false;
            } else if (eff_arch == "neutral-atom") {
                if (!pivot_policy_set) { pivot_policy = PivotPolicy::Deadline; pivot_max_age = 12; }
                if (!lower_blocks_set && cap_live >= 0) cap_lower_blocks = false;
            } else if (eff_arch == "sc-heavyhex") {
                if (!pivot_policy_set) pivot_policy = PivotPolicy::HwAware;
                if (!opt_set && task1 && group_mode >= 4) {
                    if (target_width >= 0) reorder_opt = ReorderOpt::FeedbackDepth;
                    else if (!min_area) min_area = true;
                }
            } else if (eff_arch == "ftqc-lattice") {
                if (!pivot_policy_set) { pivot_policy = PivotPolicy::Lookahead; pivot_horizon = 2; }
                if (!lower_blocks_set && cap_live >= 0) cap_lower_blocks = false;
            } else if (!target_arch.empty()) {
                throw std::invalid_argument(
                    "--target-arch must be ion-qccd, neutral-atom, sc-heavyhex, or ftqc-lattice");
            }
            if (task1 && !use_mbqc && !use_o1 && !use_lc && !use_precompile && !use_h_gadget && !dummy) {
                use_mbqc = true;
            }
        }
        const bool want_profiler = profile_latency || hw_report || !trace_shot_path.empty();
        const bool want_backend = reference || null_backend || noisy_backend || want_routed || want_profiler;
        if (want_backend && (num_threads != 1 || dummy || use_h_gadget || use_lc ||
                             use_o1 || use_precompile ||
                             (sv_mode != SvMode::Auto && sv_mode != SvMode::Compressed) ||
                             (task1 ? (!use_mbqc || cap_live >= 0) : (cap_live < 0 || use_mbqc))))
            throw std::invalid_argument(
                dummy
                    ? "use --null-backend --profile-latency (without --dummy) to profile controller latency"
                    : "live/profiling backends need --task1 --mbqc or --task2 --cap, compressed mode, one thread");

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
        pivot_max_age_default() = pivot_max_age;
        pivot_age_weight_default() = pivot_age_weight;
        pivot_horizon_default() = pivot_horizon;
        min_area_mode() = min_area;
        target_width_budget() = target_width;
        reorder_opt_mode() = reorder_opt;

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
        if (task1) {
            // [review 2026-12-05, bug 6] a negative count used to reach std::vector's size
            if (shots < 1) throw std::invalid_argument("--shots must be at least 1");
            const char* order_name = use_precompile ?
                (precomp_order == ProcessingOrder::O1 ? "O1" :
                 precomp_order == ProcessingOrder::O2 ? "O2" : "O3") : nullptr;

            std::cout << "=== PBC Compilation (Task 1"
                      << (use_lc        ? ", O1+LC"  :
                          use_mbqc      ? ", MBQC"   :
                          use_o1        ? ", O1"     :
                          use_precompile ? std::string(", 1WQC ") + order_name : "")
                      << (use_h_gadget ? ", H-gadget" : "")
                      << ") ===\n"
                      << "Circuit: " << dir << circuit << ".qasm\n"
                      << "Shots: " << shots << "  Greedy order: " << greedy_order
                      << "  Dummy: " << (dummy ? "yes" : "no")
                      << "  Threads: " << num_threads << "\n\n";

            // [review 2026-12-05, bug 9] The LC pipeline rebuilds the circuit from the graph
            // state, which maps |0..0> to the same state but is a different unitary: the
            // measured Paulis' weights are meaningful, the histogram is not (README, "Inherited
            // limitations" item 1; tests/test_lc.cpp).  stderr, so stdout parsers are unaffected.
            if (use_lc && !dummy)
                std::cerr << "WARNING: --lc without --dummy: the output histogram of the LC "
                             "pipeline is NOT a valid sample of the circuit\n"
                             "         (only the measured-Pauli weights are meaningful); "
                             "use --dummy for weights, or drop --lc to sample.\n\n";
            // [review 2026-12-05, bug 9] --h-gadget samples a wrong law on 5 of the 11 golden
            // circuits (4000 shots against the default pipeline; Toffoli0 gives 000 and 001 half
            // each instead of 000 with certainty; README, "Review fixes").  Not repaired:
            // H-gadgetization is not used by this fork.
            if (use_h_gadget && !dummy)
                std::cerr << "WARNING: --h-gadget without --dummy: the output histogram is NOT a "
                             "valid sample of the circuit\n"
                             "         (wrong on 5 of 11 test circuits); drop --h-gadget to sample.\n\n";

            // [2b, 2026-12-03] free-gadget pass (every pipeline, via QuCirc) and NF tree
            QuCirc::free_gadgets_default() = free_gadgets;
            QuCirc::group_mode_default() = group_mode;          // [2b P2]
            complete_readouts_mode() = complete_readouts;       // [Avenue 2]
            if (rank_cap > 0) group_rank_cap() = rank_cap;      // [review 2026-12-05, P1.1]
            // [review 2026-12-05, P1.2] The summary lines below need the gadgetized circuit.
            // It used to be compiled here for them alone (T-count optimizer, group pass with
            // the --reorder search, ...) and then a second time inside run_pbc*; it is now
            // compiled once, with the MSI file written as run_pbc* would, and handed over.
            MsiResult pre_msi;
            const MsiResult* prebuilt = nullptr;
            double pre_msi_time_s = 0.0;
            if (free_gadgets || nf_tree || group_mode) {
                const auto t_msi0 = std::chrono::steady_clock::now();
                QuCirc qc(dir, circuit);
                qc.set_rus_cap(rus_cap);
                pre_msi = qc.msi_circuit(dir, msi_name, use_h_gadget);
                pre_msi_time_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_msi0).count();
                prebuilt = &pre_msi;
                const MsiResult& msi = pre_msi;
                if (group_mode) {                                // [2b P2]
                    const GroupPassStats& g = msi.group;
                    std::cout << (group_mode == 4 ? "Reordered two-sided (--reorder): "
                                  : group_mode == 3 ? "Two-sided (--two-sided): "
                                  : group_mode == 2 ? "Free groups (--free-groups): "
                                                    : "Commuting merge (--merge-commuting): ");
                    if (!g.ran)
                        std::cout << "pass skipped: " << g.skip << "\n";
                    else {
                        std::cout << g.groups << " T-group(s) (largest " << g.max_group << "); "
                                  << g.merged << " T gate(s) merged";
                        if (group_mode >= 2)
                            std::cout << ", " << g.deleted_t << " deleted; CS/CCZ blocks: "
                                      << g.blocks_deleted << " deleted, " << g.blocks_reduced
                                      << " reduced (" << g.blocks_pauli << " with a Pauli correction); "
                                      << g.n_aux << " auxiliary measurement(s)";
                        if (group_mode >= 3) {
                            std::cout << ", of which " << g.n_early << " early readout(s)";
                            if (g.n_completed > 0)
                                std::cout << " (" << g.n_completed << " unread qubit(s) completed)";
                        }
                        if (group_mode == 4)                         // [reorder]
                            std::cout << "; order: " << g.moved << " magic gate(s) moved, predicted "
                                      << "register " << g.cut_before << " -> " << g.cut_after
                                      << " (area " << g.area_before << " -> " << g.area_after << ")"
                                      << " (+1 while a gadget is measured), "
                                      << g.frame_lines << " Clifford line(s) added";
                        std::cout << "; magic qubits " << g.magic_in << " -> " << g.magic_out;
                        if (g.rot_in > 0)                            // [rotations]
                            std::cout << "; rotations " << g.rot_in << " -> " << g.rot_out
                                      << " (" << g.rot_deleted << " free, deleted)";
                        std::cout << "\n";
                    }
                }
                if (free_gadgets) {
                    std::cout << "Free gadgets (--free-gadgets): ";
                    if (!msi.free_skip.empty())
                        std::cout << "pass skipped: " << msi.free_skip << "\n";
                    else {
                        std::cout << msi.free_pass << " T-type gadget(s) deleted (magic indices";
                        for (int k : msi.free_removed) std::cout << " " << k;
                        std::cout << (msi.free_removed.empty() ? " none" : "") << ")";
                        if (msi.free_blocks > 0)                          // [2b S3]
                            std::cout << "; " << msi.free_blocks << " CS/CCZ block(s) reduced to "
                                      << "Clifford (" << msi.free_block_qubits
                                      << " magic qubits removed, " << msi.n_aux
                                      << " auxiliary Z measurement(s))";
                        std::cout << "; " << msi.t_count << " magic qubits left\n";
                    }
                }
                if (nf_tree) {
                    try {
                        const NfTree tree = build_nf_tree(msi);
                        std::filesystem::create_directories(dir + "output");
                        write_nf_tree(tree, dir + "output/NF_tree.txt");
                        std::cout << "NF tree (--nf-tree): " << tree.t_count << " magic qubits, r = "
                                  << tree.r << ", A = " << tree.A << ", D = " << tree.D
                                  << ", adaptive layers " << tree.layers << " (DAG depth "
                                  << tree.depth_dag << ") -> " << dir << "output/NF_tree.txt\n";
                    } catch (const std::runtime_error& e) {   // T-only, or reduced blocks [S3]
                        std::cout << "NF tree (--nf-tree): skipped: " << e.what() << "\n";
                    }
                }
                std::cout << "\n";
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
            LcResult lc_detail;
            if (use_lc) {
                result = run_pbc_o1_lc_prebuilt(dir, circuit, msi_name, output_name,
                                                resources_name, shots, paths_to_file,
                                                dummy, greedy_order, seed, num_threads,
                                                use_h_gadget, lc_max_iter, &lc_detail, prebuilt);
            } else if (use_mbqc) {
                result = run_pbc_mbqc_prebuilt(dir, circuit, msi_name, output_name,
                                               resources_name, shots, paths_to_file,
                                               dummy, greedy_order, seed, num_threads,
                                               use_h_gadget, rus_cap, sv_mode, prebuilt,
                                               active_backend);
            } else if (use_o1) {
                result = run_pbc_o1_prebuilt(dir, circuit, msi_name, output_name,
                                             resources_name, shots, paths_to_file,
                                             dummy, greedy_order, seed, num_threads,
                                             use_h_gadget, prebuilt);
            } else if (use_precompile) {
                result = run_pbc_1wqc_prebuilt(dir, circuit, msi_name, output_name,
                                               resources_name, precomp_order, shots,
                                               paths_to_file, dummy, greedy_order,
                                               seed, num_threads, use_h_gadget, prebuilt);
            } else {
                result = run_pbc_prebuilt(dir, circuit, msi_name, output_name,
                                          resources_name, shots, paths_to_file,
                                          dummy, greedy_order, seed, num_threads,
                                          use_h_gadget, rus_cap, sv_mode, prebuilt);
            }

            std::cout << "\n=== Circuit after preprocessing (includes auxiliary wires) ===\n"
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
                      << "\n=== Compiled Circuit (Scheme 1, avg over "
                      << shots << " shots) ===\n"
                      << "Qubits: " << result.compiled_qubits
                      << "  Measured Paulis: " << result.num_measured << "\n"
                      << "Depth: " << result.compiled_depth
                      << "  H+S: " << result.compiled_hs
                      << "  CNOTs: " << result.compiled_cx << "\n";
            const bool want_report_only = null_backend || dummy;
            if (result.n_rot > 0) {
                const double rus_p_bound = rus_per_shot_failure_bound(result.n_rot, rus_cap);
                std::cout << "Gadget measurements per shot: " << result.avg_gadget_meas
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
            if (result.n_rot > 0 || sv_mode != SvMode::Auto)          // [C5]
                std::cout << "Live magic register (compressed statevector, probe shot): "
                          << result.live_probe << " qubits\n";
            if (result.skel.valid && (result.n_rot > 0 || sv_mode != SvMode::Auto))   // [P5]
                std::cout << "Dephased skeleton (report Prop. 5): A = " << result.skel.A
                          << ", D = " << result.skel.D << " per shot, r = g - "
                          << result.skel.offset << "; shots that differ: "
                          << result.shots_skel_mismatch << "\n";
            if (result.shots_skel_mismatch > 0)                        // [P5] never expected
                std::cerr << "WARNING: " << result.shots_skel_mismatch
                          << " shots differ from report Proposition 5 (A, D or r)\n";
            if (!dummy && result.sv_mode == SvMode::Compressed &&   // [#2]
                (result.n_rot > 0 || sv_mode != SvMode::Auto))
                std::cout << "Statevector: compressed, largest live register "
                          << result.sv_max_live << " qubits\n";

            if (use_precompile) {
                std::cout << "\n=== 1WQC Pre-compilation (" << order_name << ") ===\n"
                          << "Layers (d_1W): " << result.precomp_num_layers << "\n"
                          << "Avg GM weight: " << result.precomp_avg_gm_weight
                          << "  Avg CM weight: " << result.precomp_avg_cm_weight
                          << "  Avg overall: " << result.precomp_avg_weight << "\n";
            }

            if (use_lc) {
                double d_red = (lc_detail.deg_before > 1e-9)
                    ? 100.0 * (lc_detail.deg_before - lc_detail.deg_after)
                            / lc_detail.deg_before : 0.0;
                std::cout << "\n=== LC Pre-optimisation ===\n"
                          << "LC steps: " << lc_detail.lc_steps
                          << "  (max iter: " << lc_max_iter << ")\n"
                          << "Avg magic degree: " << lc_detail.deg_before
                          << " -> " << lc_detail.deg_after
                          << " (" << d_red << "% reduction)\n"
                          << "Avg magic weight: " << result.avg_magic_weight << "\n"
                          << "(See Resources file for full LC + O1 details)\n";
            } else if (use_o1) {
                std::cout << "\n=== O1 Weight Statistics (Theorem 1) ===\n"
                          << "Avg magic weight: " << result.avg_magic_weight << "\n"
                          << "(See Resources file for Theorem 1 bound details)\n";
            }

            std::cout << "\nTime: " << result.total_time_s << " s"
                      << "  (per shot: " << result.total_time_s / shots << " s)\n\n";
            if (null_backend) {
                std::cout << "Histogram: (omitted -- synthetic --null-backend dry run; no physical outcomes)\n";
            } else {
                std::cout << "Histogram:\n";
                for (const auto& [outcome, count] : result.histogram) {
                    std::cout << "  " << outcome << " : " << count << "\n";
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
                    std::cout << "\n=== Stage A Frame-Only REM ===\n"
                              << std::fixed << std::setprecision(5)
                              << "Noisy <Z0>: " << rem_res.noisy_exp_z
                              << "  Active frame reads: " << rem_res.active_frame_reads
                              << "  Scale: " << rem_res.scale_factor
                              << "  REM <Z0>: " << rem_res.mitigated_exp_z << "\n";
                } else if (mitigate_mode == "zne") {
                    zne_res = run_idle_zne(dir, circuit, prebuilt, noise_cfg, shots, seed, rus_cap);
                    std::cout << "\n=== Stage C Idle ZNE ===\n"
                              << std::fixed << std::setprecision(5)
                              << "E(1x)=" << zne_res.e1 << " E(2x)=" << zne_res.e2 << " E(3x)=" << zne_res.e3
                              << "  Linear=" << zne_res.linear << " +/- " << zne_res.linear_se
                              << "  Quadratic=" << zne_res.quadratic << " +/- " << zne_res.quadratic_se << "\n";
                } else if (mitigate_mode == "pec") {
                    pec_res = compute_pec_exp_z(result.shot_first_bit, noisy_adapter->shot_pec_weights());
                    std::cout << "\n=== Stage C Local PEC ===\n"
                              << std::fixed << std::setprecision(5)
                              << "PEC <Z0>: " << pec_res.exp_z << " +/- " << pec_res.stderr_est
                              << "  (mean |w|=" << pec_res.mean_abs_weight << ")\n";
                }
            }
            if (ran_blast && want_blast_radius) blast_rep.print_table(std::cout);
            const double rus_p_bound = rus_per_shot_failure_bound(result.n_rot, rus_cap);
            if (!json_out_path.empty()) {
                std::ostringstream js;
                js << std::fixed << std::setprecision(6)
                   << "{\"schema\":1,\"task\":\"task1\""
                   << ",\"circuit\":\"" << json_escape(dir + circuit + ".qasm") << "\""
                   << ",\"pipeline\":\"" << (use_lc ? "o1_lc" : use_mbqc ? "mbqc" : use_o1 ? "o1" : use_precompile ? "1wqc" : "string") << "\""
                   << ",\"synthetic\":" << (want_report_only ? "true" : "false")
                   << ",\"result_kind\":\"" << (null_backend ? "synthetic_profile" : (dummy ? "synthetic_dummy" : "physical")) << "\""
                   << ",\"dummy\":" << (dummy ? "true" : "false")
                   << ",\"shots\":" << shots
                   << ",\"seed\":" << seed
                   << ",\"threads\":" << num_threads
                   << ",\"group_mode\":" << group_mode
                   << ",\"complete_readouts\":" << complete_readouts
                   << ",\"min_area\":" << (min_area ? "true" : "false")
                   << ",\"pivot_policy\":\"" << pivot_policy_name(pivot_policy) << "\""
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
                    const double p50 = (prof_adapter && prof_adapter->inter_step_count() > 0)
                        ? prof_adapter->inter_step_p50_us() : 5.0;
                    js << ",\"hw_report\":";
                    hw_adapter->write_json(js, p50);
                }
                if (routed_adapter) {
                    js << ",\"routed_report\":";
                    routed_adapter->write_json(js);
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
                js << "}";
                write_json_file(js.str());
            }
            if (!want_report_only && !allow_rus_failure && result.rus_failures > 0) {
                if (reference) ref_adapter.report(std::cout);
                if (profile_latency && prof_adapter) prof_adapter->report_line(std::cout);
                if (routed_adapter) routed_adapter->print_summary(std::cout);
                if (hw_report && hw_adapter) {
                    const double p50 = (prof_adapter && prof_adapter->inter_step_count() > 0)
                        ? prof_adapter->inter_step_p50_us() : 5.0;
                    hw_adapter->print_table(std::cout, p50);
                }
                return 2;
            }

        } else if (cap_live >= 0) {   // [cap, 2026-12-04] Task 2 against the live register
            if (use_mbqc || use_h_gadget || max_magic >= 0 || free_gadgets)
                throw std::runtime_error("--cap cannot be combined with --mbqc, --h-gadget, --max-magic "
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
                if (!cap_hw_weights_set) {
                    o.hw_cost.w_cx = 0.15;
                    o.hw_cost.w_age = 0.10;
                    o.hw_cost.w_fb = 0.25;
                }
                if (routed_adapter) o.hw_cost.profile = &routed_adapter->profile();
            }
            o.precision = precision;
            o.confidence = confidence_level;
            o.seed = seed;
            o.num_threads = num_threads;
            o.greedy_order = greedy_order;
            o.rus_cap = rus_cap;
            if (!cap_observables_path.empty()) {
                // Determine qubit count from input circuit header
                int n_q = 0;
                {
                    std::ifstream qf(dir + circuit + ".qasm");
                    std::string ln;
                    while (std::getline(qf, ln)) {
                        if (ln.rfind("qreg ", 0) == 0) {
                            const auto b1 = ln.find('['), b2 = ln.find(']');
                            if (b1 != std::string::npos && b2 != std::string::npos && b2 > b1)
                                n_q += std::stoi(ln.substr(b1 + 1, b2 - b1 - 1));
                        }
                    }
                }
                const auto obs_list = cap::load_observables_file(cap_observables_path, n_q);
                std::cout << "=== Hybrid PBC Batch (Task 2), live-register cap ===\n"
                          << "Circuit: " << dir << circuit << ".qasm\n"
                          << "Cap: " << cap_live << "  Observables: " << obs_list.size()
                          << "  Precision: " << precision << "  Confidence: " << confidence_level
                          << "  Threads: " << num_threads << "\n\n";
                const auto br = cap::hybrid_cap_batch(dir, circuit, obs_list, o);
                std::cout << "QWC groups: " << br.n_groups
                          << "  Compiled samples: " << br.n_compiled
                          << "  Total shots: " << br.total_shots
                          << "  Live max: " << br.live_max
                          << "  Over cap: " << br.n_over_cap << "\n";
                if (null_backend) {
                    std::cout << "Weighted sum: (omitted -- synthetic --null-backend dry run; no physical estimate)\n"
                              << "  Time: " << br.total_time_s << " s\n\n";
                } else {
                    std::cout << std::fixed << std::setprecision(6)
                              << "Weighted sum: " << br.weighted_sum << " +/- " << br.weighted_stderr
                              << "  Time: " << br.total_time_s << " s\n\n";
                    for (const auto& ob : br.observables) {
                        std::cout << "  " << ob.label << " [g" << ob.group_idx << "]: "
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
                    std::ostringstream js;
                    js << std::fixed << std::setprecision(6)
                       << "{\"schema\":1,\"task\":\"task2_batch\""
                       << ",\"synthetic\":" << (null_backend ? "true" : "false")
                       << ",\"result_kind\":\"" << (null_backend ? "synthetic_profile" : "physical") << "\""
                       << ",\"circuit\":\"" << json_escape(dir + circuit + ".qasm") << "\""
                       << ",\"cap\":" << cap_live
                       << ",\"n_groups\":" << br.n_groups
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
                    js << "]}";
                    write_json_file(js.str());
                }
                if (!null_backend && !allow_rus_failure && (!br.rus_guarantee_valid || br.rus_failures > 0)) {
                    return 2;
                }
                return 0;
            }
            std::cout << "=== Hybrid PBC (Task 2), live-register cap"
                      << (cap_adaptive ? " [adaptive tree]" : "") << " ===\n"
                      << "Circuit: " << dir << circuit << ".qasm\n"
                      << "Cap: " << cap_live << " live magic qubits"
                      << "  Precision: " << precision << "  Confidence: " << confidence_level
                      << "  Threads: " << num_threads << "\n\n";
            const cap::CapResult r = cap::hybrid_cap(dir, circuit, o);
            const bool has_multi = (r.n_cs_in + r.n_ccz_in > 0);
            std::cout << (has_multi ? "Magic blocks (T/rz/CS/CCZ): "
                                    : (r.n_rot_in > 0 ? "Single-axis gates (T/T\u2020 + rz): " : "T gates: "))
                      << r.t_in << " input, " << r.t_opt << " after the T-count optimizer, "
                      << r.n_deleted << " free (deleted with the readout), ";
            if (r.n_blocks_reduced > 0)
                std::cout << r.n_blocks_reduced << " partially reduced (free subgroup -> 0 magic), ";
            std::cout << r.t_red << " left";
            if (r.n_rot_red + r.n_cs_red + r.n_ccz_red > 0) {
                std::cout << " (";
                bool first_tag = true;
                if (r.n_rot_red > 0) { std::cout << r.n_rot_red << " rz"; first_tag = false; }
                if (r.n_cs_red > 0)  { std::cout << (first_tag ? "" : ", ") << r.n_cs_red << " CS"; first_tag = false; }
                if (r.n_ccz_red > 0) { std::cout << (first_tag ? "" : ", ") << r.n_ccz_red << " CCZ"; }
                std::cout << ")";
            }
            std::cout << "\n"
                      << (r.n_blocks_reduced > 0
                              ? "Model register (partial-reduced, branch-tableau): "
                              : "Model register (every qubit read, reordered): ")
                      << r.reg_base;
            if (r.used_adaptive) {
                std::cout << " -> adaptive tree: " << r.adaptive_leaves << " leaves (E[W^2]="
                          << r.adaptive_ew2 << ", Lambda^2=" << (r.adaptive_l1_total * r.adaptive_l1_total)
                          << ", Z_loc=" << r.adaptive_l1_local << "), max depth "
                          << r.adaptive_max_depth << " (W_max=" << r.adaptive_w_max
                          << ", worst register: " << r.worst_reg << ")\n";
            } else {
                std::cout << " -> virtual gadgets: " << r.V.size() << " (worst register: " << r.worst_reg
                          << (r.exact ? "" : ", conservative bound") << ")\n";
            }
            std::cout << "Sample circuits compiled: " << r.n_compiled;
            if (r.n_blocks_lowered > 0)
                std::cout << " (physical CS/CCZ lowered: " << r.n_blocks_lowered << ")";
            std::cout << "; magic qubits per sample "
                      << r.magic_min << ".." << r.magic_max << "; largest live register (all shots) "
                      << r.live_max << (r.n_over_cap ? "  WARNING: " + std::to_string(r.n_over_cap) +
                                         " shot(s) above the cap" : std::string()) << "\n"
                      << "\n=== Results ===\n";
            if (null_backend) {
                std::cout << "Estimated probability: (omitted -- synthetic --null-backend dry run; no physical estimate or confidence guarantee)\n";
            } else {
                std::cout << "Estimated probability: " << r.probability << "\n";
            }
            if (r.rus_max_ladders > 0 || r.rus_failures > 0) {
                std::cout << "RUS cap: " << r.rus_cap_used
                          << "  Max ladders/shot: " << r.rus_max_ladders
                          << "  Failures: " << r.rus_failures
                          << "  Failed shots: " << r.rus_failed_shots << "/" << r.nr_samples
                          << "  Sys error bound: " << std::scientific << r.rus_sys_error_bound
                          << std::defaultfloat
                          << "  Guarantee valid: " << (r.rus_guarantee_valid ? "true" : "false") << "\n";
                if (!r.rus_guarantee_valid || r.rus_failures > 0) {
                    std::cerr << "WARNING: capped RUS failure/systematic-error warning: rus_failures="
                              << r.rus_failures << ", failed_shots=" << r.rus_failed_shots
                              << "/" << r.nr_samples << ", sys_error_bound="
                              << std::scientific << r.rus_sys_error_bound << std::defaultfloat
                              << (r.rus_guarantee_valid
                                      ? " (reserved inside precision budget)"
                                      : " (exceeds requested precision; confidence guarantee INVALID)")
                              << "\n";
                }
            }
            std::cout << "Samples: " << r.nr_samples;
            if (r.used_adaptive && r.static_samples_ref > 0)
                std::cout << " (vs static " << (cap_opt_sampling ? "ZS " : "Hoeffding ")
                          << r.static_samples_ref << ": "
                          << (static_cast<double>(r.static_samples_ref) / r.nr_samples) << "x fewer)";
            std::cout << "\n"
                      << (r.used_adaptive ? (cap_opt_sampling ? "Tree L1 norm (Z): " : "RMS weight (sqrt E[W^2]): ")
                                          : "L1 norm: ") << r.l1_norm << "\n"
                      << "Time: " << r.total_time_s << " s\n";
            if (prof_adapter) prof_adapter->set_offline_compile_ms(r.plan_time_s * 1e3);
            if (!json_out_path.empty()) {
                std::ostringstream js;
                js << std::fixed << std::setprecision(6)
                   << "{\"schema\":1,\"task\":\"task2_cap\""
                   << ",\"synthetic\":" << (null_backend ? "true" : "false")
                   << ",\"result_kind\":\"" << (null_backend ? "synthetic_profile" : "physical") << "\""
                   << ",\"circuit\":\"" << json_escape(dir + circuit + ".qasm") << "\""
                   << ",\"cap\":" << cap_live
                   << ",\"adaptive_requested\":" << (cap_adaptive ? "true" : "false")
                   << ",\"used_adaptive\":" << (r.used_adaptive ? "true" : "false")
                   << ",\"opt_sampling\":" << (cap_opt_sampling ? "true" : "false")
                   << ",\"requested_precision\":" << precision
                   << ",\"requested_confidence\":" << confidence_level;
                if (!null_backend && r.rus_guarantee_valid) {
                    js << ",\"precision\":" << precision
                       << ",\"confidence\":" << confidence_level;
                }
                js << ",\"seed\":" << seed
                   << ",\"threads\":" << num_threads
                   << ",\"pivot_policy\":\"" << pivot_policy_name(pivot_policy) << "\""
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
                    js << ",\"probability\":" << r.probability
                       << ",\"expectation_z\":" << (1.0 - 2.0 * r.probability);
                }
                js << ",\"offline_plan_ms\":" << std::setprecision(3) << (r.plan_time_s * 1e3)
                   << ",\"total_wall_s\":" << std::setprecision(6) << r.total_time_s;
                if (prof_adapter) {
                    js << ",\"latency_profile\":";
                    prof_adapter->write_json(js);
                }
                if (hw_adapter) {
                    const double p50 = (prof_adapter && prof_adapter->inter_step_count() > 0)
                        ? prof_adapter->inter_step_p50_us() : 5.0;
                    js << ",\"hw_report\":";
                    hw_adapter->write_json(js, p50);
                }
                if (routed_adapter) {
                    js << ",\"routed_report\":";
                    routed_adapter->write_json(js);
                }
                js << "}";
                write_json_file(js.str());
            }
            if (!null_backend && !allow_rus_failure && (!r.rus_guarantee_valid || r.rus_failures > 0)) {
                if (reference) ref_adapter.report(std::cout);
                if (profile_latency && prof_adapter) prof_adapter->report_line(std::cout);
                if (routed_adapter) routed_adapter->print_summary(std::cout);
                if (hw_report && hw_adapter) {
                    const double p50 = (prof_adapter && prof_adapter->inter_step_count() > 0)
                        ? prof_adapter->inter_step_p50_us() : 5.0;
                    hw_adapter->print_table(std::cout, p50);
                }
                return 2;
            }
        } else { // task2
            std::cout << "=== Hybrid PBC (Task 2) ===\n"
                      << "Circuit: " << dir << circuit << ".qasm\n"
                      << (max_magic >= 0 ? "Max physical magic qubits: " + std::to_string(max_magic)
                                         : "Virtual qubits: " + std::to_string(virtual_qubits))
                      << "  Precision: " << precision
                      << "  Confidence: " << confidence_level
                      << "  Greedy order: " << greedy_order
                      << "  Threads: " << num_threads
                      << (use_mbqc ? "  [MBQC]" : "") << "\n\n";

            // [review 2026-12-05, P1.1] the group pass is Task 1 only (--cap runs its own, with
            // the default cap its register model was checked with)
            if (rank_cap > 0) throw std::invalid_argument("--group-rank-cap is a Task 1 option");
            // [review 2026-12-05, bug 9] as in Task 1: with --h-gadget the estimate is wrong
            // (0.5 for an exact 0.146 on Toy2-input-hybrid, 0.507 for an exact 0 on Toffoli0-hybrid)
            if (use_h_gadget)
                std::cerr << "WARNING: --h-gadget in Task 2: the estimate is NOT the probability of "
                             "the circuit\n"
                             "         (0.5 instead of 0.146 on a test circuit); drop --h-gadget to estimate.\n\n";
            // [2b S1.4] free-gadget pass inside QuCircT2::msi_circuit (before virtualization)
            QuCirc::free_gadgets_default() = free_gadgets;
            if (group_mode)                                      // [2b P2]
                std::cout << "Note: --merge-commuting / --free-groups / --two-sided / --reorder are Task 1 only "
                          << "(ignored here)\n\n";
            // [review 2026-12-05, P1.2] as in Task 1: compiled once.  If it throws, the run
            // below compiles again and reports the error, as before.
            MsiResult pre_msi;
            const MsiResult* prebuilt = nullptr;
            if (free_gadgets) {
                QuCircT2 qc(dir, circuit, virtual_qubits, max_magic);
                try {
                    pre_msi = qc.msi_circuit(dir, msi_name, use_h_gadget);
                    prebuilt = &pre_msi;
                    const MsiResult& msi = pre_msi;
                    std::cout << "Free gadgets (--free-gadgets): ";
                    if (!msi.free_skip.empty())
                        std::cout << "pass skipped: " << msi.free_skip << "\n\n";
                    else
                        std::cout << msi.free_pass << " T-type gadget(s) deleted before choosing "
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
                                           use_h_gadget, max_magic, prebuilt)
                : hybrid_pbc_prebuilt(dir, circuit, msi_name, resources_name,
                                      greedy_order, virtual_qubits, precision,
                                      confidence_level, seed, num_threads,
                                      use_h_gadget, max_magic, prebuilt);

            std::cout << "\n=== Results ===\n"
                      << "Estimated probability: " << result.probability << "\n"
                      << "Samples: " << result.nr_samples << "\n"
                      << "L1 norm: " << result.l1_norm << "\n"
                      << "Time: " << result.total_time_s << " s\n";
            if (!json_out_path.empty()) {
                std::ostringstream js;
                js << std::fixed << std::setprecision(6)
                   << "{\"schema\":1,\"task\":\"task2_vq\""
                   << ",\"circuit\":\"" << json_escape(dir + circuit + ".qasm") << "\""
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
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    if (reference) ref_adapter.report(std::cout);
    if (null_backend && !profile_latency) null_adapter.report(std::cout);
    if (noisy_backend && noisy_adapter) noisy_adapter->print_summary(std::cout);
    if (profile_latency && prof_adapter) prof_adapter->report_line(std::cout);
    if (routed_adapter) routed_adapter->print_summary(std::cout);
    if (hw_report && hw_adapter) {
        const double p50 = (prof_adapter && prof_adapter->inter_step_count() > 0)
            ? prof_adapter->inter_step_p50_us() : 5.0;
        hw_adapter->print_table(std::cout, p50);
    }
    return 0;
}
