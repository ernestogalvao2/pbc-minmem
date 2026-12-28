// qasm_parser.h — OpenQASM 2.0 parser and magic-state injection for PBC.
// Ported from input_prep_t1.py (F.C.R. Peres) to C++.
// [OPT FORK] Forked from ../PBC_cpp/ for algorithmic experimentation.
//
// QuCirc reads a Clifford+T .qasm file, validates it, and produces the
// gadgetized adaptive Clifford circuit used by the PBC compilation loop.

#pragma once

#include "circuit_prepass.h"
#include "gadgets.h"
#include "rot_reduce.h"

#include <stdexcept>
#include <string>
#include <vector>

// ---------- Error types ----------

class RegisterInputError : public std::runtime_error {
public:
    RegisterInputError()
        : std::runtime_error(
              "Invalid circuit form: registers are not correctly specified!") {}
    explicit RegisterInputError(const std::string& detail)
        : std::runtime_error("Invalid circuit form: " + detail) {}
};

class MeasurementInputError : public std::runtime_error {
public:
    MeasurementInputError()
        : std::runtime_error(
              "Invalid circuit form: circuit has no measurements!") {}
    explicit MeasurementInputError(const std::string& detail)
        : std::runtime_error("Invalid circuit form: " + detail) {}
};

class StabilizerInputError : public std::runtime_error {
public:
    StabilizerInputError()
        : std::runtime_error(
              "Compilation is unnecessary: input is a stabilizer circuit.") {}
};

class NonCliffordTGenInputError : public std::runtime_error {
public:
    NonCliffordTGenInputError()
        : std::runtime_error(
              "Invalid circuit form: illegal operations are being used!") {}
    explicit NonCliffordTGenInputError(const std::string& detail)
        : std::runtime_error(
              "Invalid circuit form: " + detail) {}
};

// [B1 fix, 2026-12-02] A gate acts on a qubit that was already measured
// (genuine mid-circuit measurement), which the PBC drivers do not support.
class MidCircuitMeasurementError : public std::runtime_error {
public:
    explicit MidCircuitMeasurementError(const std::string& line)
        : std::runtime_error(
              "Invalid circuit form: a gate acts on an already measured qubit "
              "(mid-circuit measurement is not supported): " +
              line.substr(0, line.find_last_not_of("\r\n") + 1)) {}
};

// [magic fork] A multi-qubit magic gate (ccx/ccz/cs/csdg) repeats an operand.
class RepeatedOperandError : public std::runtime_error {
public:
    explicit RepeatedOperandError(const std::string& line)
        : std::runtime_error(
              "Invalid circuit form: repeated qubit in multi-qubit gate: " + line) {}
};

// [magic fork] A non-T gadget reached a code path that only supports T/T†.
class TOnlyPathError : public std::runtime_error {
public:
    explicit TOnlyPathError(const std::string& path)
        : std::runtime_error(path + " supports only T/T† gadgets "
                             "(circuit contains non-T magic gates or rotations)") {}
};

// ---------- Verification result ----------

struct VerifyResult {
    std::vector<std::string> circuit_list;  // cleaned lines, registers renamed
    int q_count;   // number of qubits
    int t_count;   // number of T gates
    int mmt_count; // number of measurements
    int n_cs = 0;  // [magic fork] cs + csdg gates
    int n_ccz = 0; // [magic fork] ccz + ccx gates (ccx expanded to h·ccz·h)
    int n_rot = 0; // [M5] rz/p/u1 rotations left after rewriting multiples of pi/4
    bool has_reset = false;       // [E1] native mid-circuit reset q[i];
    bool has_pauli_noise = false; // [E5] native per-shot stochastic Pauli noise
};

// ---------- MSI (magic-state injection) result ----------

struct MsiResult {
    std::vector<std::string> circuit_list;  // gadgetized circuit lines
    int q_count;   // qubits in original circuit
    // Magic-register size = total magic qubits (n_t + 2 n_cs + 3 n_ccz).
    // Equals the number of T-type gates for Clifford+T input (as in PBC_cpp_opt).
    int t_count;
    int cx_count;  // CNOT count in original circuit
    int hs_count;  // single-qubit Clifford count (H + S) in original
    int nr_mmts;   // total measurements in gadgetized circuit
    std::vector<int> tdg_indices;  // which magic qubit indices are T† (0-based)
    // Resource state of each block of the q_magic register (in register order).
    // Legacy T-only consumers keep using tdg_indices.
    std::vector<MagicBlock> magic_blocks;
    // [magic fork] gadget counts after T-count optimization.
    int n_t = 0;    // T + T†
    int n_cs = 0;   // CS + CS†
    int n_ccz = 0;  // CCZ (incl. expanded CCX)
    // [magic fork, M3] Task 2 only: virtual gadgets (first = ABSOLUTE q_stab index
    // of the block's first virtual qubit) and their total qubit count.
    // t_count includes virtual qubits; the q_magic register has t_count - n_virtual_qubits.
    std::vector<MagicBlock> virtual_blocks;
    int n_virtual_qubits = 0;
    // [M5] Arbitrary-angle rotations (Task 1 only): number of rotations and the
    // magic qubits their repeat-until-success ladders reserve (included in t_count;
    // a rung's qubit is only used if all earlier rungs failed).
    // [2026-12-02] n_rot counts the rotations compiled to ladders, i.e. after the
    // T-count optimizer merged or dropped some; n_rot_input those of the input (after
    // multiples of pi/4 became Clifford+T).  RUS mode is on iff n_rot > 0.
    int n_rot = 0;
    int n_rus_qubits = 0;
    int n_rot_input = 0;
    std::vector<int> rus_ladder_len{}; // [2026-12-02] rungs of each compiled ladder
    // [2b, 2026-12-03] Free-gadget pass (--free-gadgets, nf_tree.h): -1 = not requested,
    // otherwise the number of gadgets deleted; free_removed = their magic indices before
    // deletion; free_skip = why the pass did nothing ("" if it ran).
    int free_pass = -1;
    std::vector<int> free_removed{};
    std::string free_skip{};
    // [2b S3] CS/CCZ blocks replaced by Clifford operations (reduce_blocks): blocks, magic
    // qubits removed, and auxiliary q_stab qubits added (q_count includes them).
    int free_blocks = 0;
    int free_block_qubits = 0;
    int n_aux = 0;
    // [2b P2] free-group pass (--merge-commuting / --free-groups, rot_reduce.h); its
    // auxiliary qubits are included in n_aux and q_count.
    GroupPassStats group{};
    // General-purpose cost-guarded pre-compilation portfolio (--prepass, circuit_prepass.h).
    PrepassStats prepass{};
    // Optional compiled adaptive schedule IR (populated when CompileConfig::capture_schedule is true).
    CompiledSchedule schedule{};
    bool has_schedule = false;
};

// Thread-safe per-call compilation configuration for QuCirc (bypasses process-wide globals).
struct CompileConfig {
    int group_mode = 0;
    PrepassMode prepass_mode = PrepassMode::Off;
    bool free_gadgets = false;
    int rus_cap = 20;
    bool skip_t_opt = false;
    bool sim_direct_rz = false;
    bool capture_schedule = false;
    RotReduceConfig rot{};

    static CompileConfig from_globals();
};

// [magic fork] Throw TOnlyPathError unless every gadget is T/T†.
void require_t_only(const MsiResult& msi, const std::string& path);

// ---------- QuCirc ----------

class QuCirc {
public:
    QuCirc(const std::string& file_loc, const std::string& file_name);

    // [review 2026-12-05, P1.2] Number of msi_circuit calls (QuCirc and QuCircT2) so far in this
    // process: lets the tests check that a driver given a prebuilt circuit compiles nothing.
    static long compile_count();

    // [review 2026-12-05, P1.5] A circuit given as OpenQASM text instead of a file (the
    // --cap driver compiles thousands of sample circuits; it used to write each one to a
    // shared file and read it back).  Read exactly as a file with that content would be.
    static QuCirc from_text(const std::string& qasm_text);
    // Pre-split canonical OpenQASM lines (already normalized, no comments/CRLF/aliases):
    // skips stringstream/getline/alias expansion in --cap sample compilation.
    static QuCirc from_lines(std::vector<std::string> lines);

    // Read and clean the QASM file (remove blanks, comments).
    std::vector<std::string> get_circuit_data() const;

    // Validate Clifford+T, rename registers to q_stab/c_stab.
    VerifyResult verify_input_circuit() const;

    // Produce the gadgetized adaptive Clifford circuit.
    // Optionally writes the MSI circuit to a file.
    // When use_h_gadget is true, internal H gates are gadgetized before
    // phase polynomial optimization to enlarge {CNOT,T,S} regions.
    MsiResult msi_circuit(const std::string& msi_file_loc,
                          const std::string& msi_file_name,
                          bool use_h_gadget = false) const;

    // [M5] Maximum number of rungs of a repeat-until-success ladder for a
    // non-dyadic angle (failure probability 2^-cap per rotation).  Default 20.
    // [B2 fix, 2026-12-02] 1 <= cap <= 52: a ladder needs at least one rung, and beyond
    // 52 rungs the angles 2^j theta (mod 2 pi) have no correct bits left in double precision.
    // [2b, 2026-12-03] Delete free T/T† gadgets (rank closure, nf_tree.h) before the MSI
    // file is written.  Off by default; the process-wide default (set once by main for
    // --free-gadgets) is copied by the constructor, so every pipeline gets it.
    void set_free_gadgets(bool on) { free_gadgets_ = on; }
    static bool& free_gadgets_default() { static bool on = false; return on; }
    // [2b P2] Free-group pass (rot_reduce.h) after the T-count optimizer: 0 = off,
    // 1 = --merge-commuting (unitary merge of commuting T gates), 2 = --free-groups
    // (merge + free-subgroup reduction + block closure; Task 1 only, supersedes
    // --free-gadgets), 3 = --two-sided (2 + early readout measurements), 4 = --reorder (3 with
    // the magic gates in a new order, rot_reduce.h step 5).  Same default
    // mechanism as free_gadgets.
    void set_group_mode(int mode) { group_mode_ = mode; }
    static int& group_mode_default() { static int mode = 0; return mode; }
    void set_prepass_mode(PrepassMode mode) { prepass_mode_ = mode; }
    void set_complete_readouts(int mode) { complete_readouts_ = mode; }
    void set_skip_t_opt(bool on) { skip_t_opt_ = on; }
    void set_no_t_merge(bool on) { no_t_merge_ = on; }
    void set_sim_direct_rz(bool on) { sim_direct_rz_ = on; }
    static bool& sim_direct_rz_default() { static bool on = false; return on; }
    void set_reorder_exact_k(int k) { reorder_exact_k_ = k; }
    void set_capture_schedule(bool on) { capture_schedule_ = on; }

    // Apply a complete thread-safe CompileConfig (bypasses all process-wide globals).
    void set_compile_config(const CompileConfig& cfg) {
        explicit_cfg_ = cfg;
        use_explicit_cfg_ = true;
        group_mode_ = cfg.group_mode;
        prepass_mode_ = cfg.prepass_mode;
        free_gadgets_ = cfg.free_gadgets;
        set_rus_cap(cfg.rus_cap);
        skip_t_opt_ = cfg.skip_t_opt;
        no_t_merge_ = cfg.rot.no_t_merge;
        complete_readouts_ = cfg.rot.complete_readouts;
        sim_direct_rz_ = cfg.sim_direct_rz;
        reorder_exact_k_ = cfg.rot.reorder_exact_k;
        capture_schedule_ = cfg.capture_schedule;
    }

    void set_rus_cap(int cap) {
        if (cap < 1 || cap > 52)
            throw std::invalid_argument("--rus-cap must be between 1 and 52, not " +
                                        std::to_string(cap));
        rus_cap_ = cap;
    }

protected:
    std::string file_path_;  // full path to .qasm file
    bool from_text_ = false; // [P1.5] the circuit is text_ (from_text), not a file
    std::string text_;
    int rus_cap_ = 20;
    bool free_gadgets_ = free_gadgets_default();   // [2b]
    int group_mode_ = group_mode_default();        // [2b P2]
    PrepassMode prepass_mode_ = prepass_mode_default();
    int complete_readouts_ = -1;                   // [C10] -1 = use global complete_readouts_mode()
    bool skip_t_opt_ = false;                      // [C10-C1] preserve lowered/pinned block order
    bool no_t_merge_ = false;                      // [C10-C1] single-block schedule in free_group_pass
    bool sim_direct_rz_ = sim_direct_rz_default(); // [E2] direct classical rotation injection (no RUS)
    int reorder_exact_k_ = -1;                     // -1 = use global reorder_exact_k_default()
    bool capture_schedule_ = false;                // populate MsiResult::schedule
    bool use_explicit_cfg_ = false;
    CompileConfig explicit_cfg_{};
    bool from_lines_ = false;
    std::vector<std::string> lines_;

    static bool starts_with(const std::string& s, const std::string& prefix);
    std::string source_label() const;
    std::vector<std::pair<std::string, int>> get_circuit_statements() const;
};

// ---------- VirtualQubitError ----------

class VirtualQubitError : public std::runtime_error {
public:
    VirtualQubitError()
        : std::runtime_error(
              "The requested number of virtual qubits is invalid!") {}
};

// ---------- QuCircT2 (Task 2: hybrid PBC with virtual qubits) ----------

class QuCircT2 : public QuCirc {
public:
    // virtual_qubits: number of virtual GADGETS, the first ones in circuit order
    //   (= virtual qubits for Clifford+T input, as in PBC_cpp_opt).
    // max_magic >= 0 [magic fork]: instead virtualize the gadget set that leaves
    //   <= max_magic physical magic qubits with the smallest prod l1^2 (exact, M4).
    QuCircT2(const std::string& file_loc, const std::string& file_name,
             int virtual_qubits, int max_magic = -1);

    // Validate Clifford+T + check virtual_qubits in [1, t_count-1].
    // Requires exactly 1 measurement (not just >= 1 like Task 1).
    VerifyResult verify_input_circuit() const;

    // Produce gadgetized circuit with virtual qubits:
    // - q_stab grows to q_count + virtual_qubits
    // - first virtual_qubits T gates gadgetize into q_stab, rest into q_magic
    MsiResult msi_circuit(const std::string& msi_file_loc,
                          const std::string& msi_file_name,
                          bool use_h_gadget = false) const;

private:
    int virtual_qubits_;
    int max_magic_;
};
