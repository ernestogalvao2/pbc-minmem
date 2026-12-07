// main.cpp — CLI entry point for CompHybPBC (C++ optimized fork).
//
// Usage:
//   pbc --task1 <dir> <circuit> [options]
//   pbc --task2 <dir> <circuit> [options]
//
// [OPT FORK] Forked from ../PBC_cpp/ for algorithmic experimentation.

#include "graph_pbc.h"
#include "hybrid_cap.h"
#include "lc_optimizer.h"
#include "nf_tree.h"
#include "onewqc.h"
#include "pbc_compiler.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>

static void print_usage(const char* prog) {
    std::cerr
        << "CompHybPBC — Pauli-Based Computation compiler and simulator\n"
        << "  (C++ port of Peres & Galvao, Quantum 7, 1126 (2023))\n\n"
        << "Usage:\n"
        << "  " << prog << " --task1 <dir> <circuit> [options]\n"
        << "  " << prog << " --task2 <dir> <circuit> [options]\n\n"
        << "Arguments:\n"
        << "  <dir>       Directory containing the input .qasm file\n"
        << "  <circuit>   Name of the .qasm file (without extension)\n\n"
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
        << "  --complete-readouts [off|z|xyz]\n"
        << "                     Complete partial readouts (m < n) with a commuting stabilizer\n"
        << "                     basis on unread qubits AFTER free-group closure, for early\n"
        << "                     readouts and --reorder (bare flag = xyz; default: off).\n"
        << "                     Output law unchanged.  Task 1 only\n"
        << "  --group-rank-cap K Largest rank of a group of commuting T gates for the four\n"
        << "                     flags above (default 12, 1..63).  A larger value lets a whole\n"
        << "                     layer of commuting rotations on more qubits form one group\n"
        << "  --nf-tree          Write the normal-form PBC tree (reference branch, types,\n"
        << "                     branchers, adaptive layers) to <dir>/output/NF_tree.txt\n"
        << "  --sv-mode M        Statevector representation of the magic register (default and\n"
        << "                     --mbqc pipelines): auto (= compressed, memory ~2^(q+1) instead\n"
        << "                     of 2^t), eager (inherited, 2^t), lazy, compressed\n"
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
        << "  --opt-sampling     [cap] Optimal subtree-l1 importance sampling (Z^2 <= E[W^2]) + Zubkov-Serov Binomial bound\n"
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
        << "Examples:\n"
        << "  " << prog << " --task1 circuits/ Toy1-input --shots 2048\n"
        << "  " << prog << " --task2 circuits/ Toy2-input-hybrid --vq 1\n";
}

static bool match(const char* arg, const char* flag) {
    return std::strcmp(arg, flag) == 0;
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        print_usage(argv[0]);
        return 1;
    }

    bool task1 = false;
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
    double precision = 0.01;
    double confidence_level = 0.99;
    std::string msi_name = "MSI";
    std::string output_name = "Compilation_data";
    std::string resources_name = "Resources_data";
    bool use_precompile = false;
    bool use_h_gadget = false;
    int rus_cap = 20;   // [M5]
    SvMode sv_mode = SvMode::Auto;   // [#2]
    bool use_mbqc = false;
    bool free_gadgets = false;   // [2b]
    bool nf_tree = false;        // [2b]
    int group_mode = 0;          // [2b P2] 1 = --merge-commuting, 2 = --free-groups, 3 = --two-sided, 4 = --reorder
    int complete_readouts = 0;   // [Avenue 2] 0 = off, 1 = z, 2 = xyz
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

    dir = argv[2];
    circuit = argv[3];

    // Ensure dir ends with /
    if (!dir.empty() && dir.back() != '/') {
        dir += '/';
    }

    // Parse optional flags
    for (int i = 4; i < argc; ++i) {
        if (match(argv[i], "--shots") && i + 1 < argc) {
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
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                std::string m = argv[++i];
                if (m == "off" || m == "0") complete_readouts = 0;
                else if (m == "z" || m == "Z" || m == "1") complete_readouts = 1;
                else if (m == "xyz" || m == "XYZ" || m == "2") complete_readouts = 2;
                else {
                    std::cerr << "Error: --complete-readouts must be off, z, or xyz\n";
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
            virtual_qubits = std::atoi(argv[++i]);
        } else if (match(argv[i], "--rus-cap") && i + 1 < argc) {
            rus_cap = std::atoi(argv[++i]);
            if (rus_cap < 1 || rus_cap > 52) {             // [B2 fix]
                std::cerr << "Error: --rus-cap must be between 1 and 52\n";
                return 1;
            }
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
            cap_live = std::atoi(argv[++i]);
        } else if (match(argv[i], "--adaptive")) {
            cap_adaptive = true;
        } else if (match(argv[i], "--bennett")) {
            cap_bennett = true;
        } else if (match(argv[i], "--opt-sampling")) {
            cap_opt_sampling = true;
        } else if (match(argv[i], "--no-lower-blocks")) {
            cap_lower_blocks = false;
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

    try {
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
            if (free_gadgets || nf_tree || group_mode) {
                QuCirc qc(dir, circuit);
                qc.set_rus_cap(rus_cap);
                pre_msi = qc.msi_circuit(dir, msi_name, use_h_gadget);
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
                                               use_h_gadget, rus_cap, sv_mode, prebuilt);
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

            std::cout << "\n=== Original Circuit ===\n"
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
            if (result.n_rot > 0)
                std::cout << "Gadget measurements per shot: " << result.avg_gadget_meas
                          << "  RUS failures: " << result.rus_failures << "\n";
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
                      << "  (per shot: " << result.total_time_s / shots << " s)\n\n"
                      << "Histogram:\n";

            for (const auto& [outcome, count] : result.histogram) {
                std::cout << "  " << outcome << " : " << count << "\n";
            }

        } else if (cap_live >= 0) {   // [cap, 2026-12-04] Task 2 against the live register
            if (use_mbqc || use_h_gadget || max_magic >= 0 || free_gadgets)
                throw std::runtime_error("--cap cannot be combined with --mbqc, --h-gadget, --max-magic "
                                         "or --free-gadgets (it deletes free gadgets itself)");
            cap::CapOptions o;
            o.cap = cap_live;
            o.adaptive = cap_adaptive;
            o.use_bennett = cap_bennett;
            o.opt_sampling = cap_opt_sampling;
            o.lower_physical_blocks = cap_lower_blocks;
            o.partial_reduce_blocks = cap_partial_reduce;
            o.precision = precision;
            o.confidence = confidence_level;
            o.seed = seed;
            o.num_threads = num_threads;
            o.greedy_order = greedy_order;
            o.rus_cap = rus_cap;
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
                          << r.adaptive_ew2 << ", Z^2=" << (r.adaptive_l1_total * r.adaptive_l1_total)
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
                      << "\n=== Results ===\n"
                      << "Estimated probability: " << r.probability << "\n"
                      << "Samples: " << r.nr_samples;
            if (r.used_adaptive && r.static_samples_ref > 0)
                std::cout << " (vs static " << (cap_opt_sampling ? "ZS " : "Hoeffding ")
                          << r.static_samples_ref << ": "
                          << (static_cast<double>(r.static_samples_ref) / r.nr_samples) << "x fewer)";
            std::cout << "\n"
                      << (r.used_adaptive ? (cap_opt_sampling ? "Tree L1 norm (Z): " : "RMS weight (sqrt E[W^2]): ")
                                          : "L1 norm: ") << r.l1_norm << "\n"
                      << "Time: " << r.total_time_s << " s\n";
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
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
