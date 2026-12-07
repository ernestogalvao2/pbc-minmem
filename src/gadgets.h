// gadgets.h — magic-state gadget library for PBC_cpp_magic.
//
// A gadget implements a diagonal gate D = diag(exp(i f(x))) on k data qubits by
// consuming the resource state D|+>^k on k magic qubits:
//
//     cx data_j -> magic_j          (j = 0..k-1)
//     measure magic_j -> s_j        (Z basis)
//     correction C_s = diag(exp(i [f(x) - f(x xor s)]))   (Clifford for level-3 D)
//
// The correction is a product of factors, each conditioned on a SUBSET of the
// outcome bits (e.g. CCZ needs Z_3 conditioned on s_1 AND s_2).  Each factor is
// emitted right after the measurement of the LAST bit it depends on; this is
// valid because the factors act on data qubits only and commute with the
// gadget's remaining Z-type measurements.
//
// Emitted QASM (one line per primitive gate, primitives = h, s, cx):
//     if(c_magic[a]==1) s q_stab[i];
//     if(c_magic[a]==1&&c_magic[b]==1) s q_stab[i];
//
// M1 (2026-12-01): T and T†; emission bit-identical to the hard-coded gadgets
// of PBC_cpp_opt.  M2 (2026-12-01): CS, CS† (2 magic qubits) and CCZ (3).
// Correction factor lists verified numerically (exact, up to global phase).

#pragma once

#include <string>
#include <vector>

class Statevector;

// Rot [M5]: one rung of a repeat-until-success ladder for P(theta) = diag(1, e^{i theta});
// resource state P(angle)|+>, angle stored in MagicBlock::angle.
enum class GadgetKind { T, Tdg, CS, CSdg, CCZ, Rot };

// Short name ("t", "tdg", "cs", "csdg", "ccz") = the QASM gate it implements.
const char* gadget_name(GadgetKind kind);

// True for the single-qubit T / T† gadgets (the only kinds the legacy
// 1WQC / graph-PBC / LC / H-gadget paths support).
inline bool is_t_like(GadgetKind k) { return k == GadgetKind::T || k == GadgetKind::Tdg; }

// Number of magic qubits consumed by one gadget of this kind.
int gadget_size(GadgetKind kind);

// A contiguous block of magic qubits holding one resource state.
// `first` is the index of the block's first qubit inside the q_magic register.
struct MagicBlock {
    GadgetKind kind;
    int first;
    int size;
    double angle = 0.0;   // [M5] Rot only: resource state P(angle)|+>
};

// One primitive Clifford gate of a correction, conditioned on a subset of the
// gadget's outcome bits (indices 0..k-1 into the gadget's own measurements).
struct CorrectionFactor {
    std::vector<int> cond;       // gadget-local outcome bits, all must be 1
    char op;                     // 'h', 's' or 'c' (cx)
    int a;                       // gadget-local data qubit index (control for cx)
    int b;                       // target for cx (gadget-local), else -1
};

// Correction factors of a gadget, in application order.
std::vector<CorrectionFactor> gadget_corrections(GadgetKind kind);

// Emit the gadget's QASM lines.
//   data[j]  : data-qubit operand string, e.g. "q_stab[3]"
//   magic[j] : magic-qubit operand string, e.g. "q_magic[0]" (or "q_stab[5]"
//              for a hybrid virtual qubit)
//   cbit[j]  : classical bit string, e.g. "c_magic[0]"
std::vector<std::string> emit_gadget(GadgetKind kind,
                                     const std::vector<std::string>& data,
                                     const std::vector<std::string>& magic,
                                     const std::vector<std::string>& cbit);

// Prepare a block's resource state on statevector qubits
// [offset + b.first, offset + b.first + b.size), assumed to be in |0...0>.
void prepare_magic_block(Statevector& sv, const MagicBlock& b, int offset = 0);

// Legacy bridge: one T/T† block per magic qubit, T† where listed in tdg_indices.
std::vector<MagicBlock> blocks_from_tdg(int t_count,
                                        const std::vector<int>& tdg_indices);

// [M5] Repeat-until-success ladder for P(theta) on one data qubit.
// Rung j (j = 0..L-1) consumes P(2^j theta)|+> on magic[j]; its CNOT and measurement
// run only if rung j-1 ran and failed (outcome 1):
//     [if(c_{j-1}==1)] cx data,magic[j];
//     [if(c_{j-1}==1)] measure magic[j] -> cbit[j];
// A skipped (conditional) measurement leaves its bit at 0, which stops the ladder.
// After j failures the data carries P(-(2^j - 1) theta); rung j succeeding (outcome 0)
// completes P(theta).  If all L rungs fail, P(2^L theta) is still missing:
//     final_s >= 0 : it is Clifford, S^final_s, emitted as final_s lines "if(c_{L-1}==1) s data;";
//     final_s <  0 : capped ladder, "if(c_{L-1}==1) rusfail data;" (counted, not applied).
std::vector<std::string> emit_rus_ladder(const std::string& data,
                                         const std::vector<std::string>& magic,
                                         const std::vector<std::string>& cbit,
                                         int final_s);

// [M5] Angle analysis for rz/p/u1.  Reduces theta mod 2 pi.  If theta = pi a / 2^m with
// a odd and m <= DYADIC_MAX_M, returns m (m <= 2: Clifford+T) and sets *a (in [0, 2^{m+1}));
// otherwise returns -1.  *reduced = theta mod 2 pi in [0, 2 pi).
// [review 2026-12-05, bug 8] The comment used to say "m <= 62"; the search always stopped at
// 2^m > 1e6, i.e. after m = 20, because beyond it the relative 1e-9 test cannot tell a dyadic
// angle from its neighbours.  The bound is now a named constant with the same value: a dyadic
// angle with m > 20 (e.g. the smallest rotations of a QFT on more than 21 qubits) is treated
// as a generic angle (-1: a repeat-until-success ladder of at most --rus-cap rungs).  The
// test is |theta 2^m / pi - a| <= 1e-9 max(1, a): an angle that close to a dyadic one is
// taken as dyadic, and in particular |theta| <= 1e-9 pi (m >= 30) is the identity (m = 0, a = 0).
constexpr int DYADIC_MAX_M = 20;
int dyadic_angle(double theta, long long* a, double* reduced);

// [M5] Parse an OpenQASM angle expression: numbers, pi, + - * / and parentheses.
// Throws std::runtime_error on bad syntax.
double parse_angle(const std::string& expr);

// Parse the condition of an if-line, "if(c_magic[3]==1&&c_stab[5]==1) ...",
// into its bit keys {"c_magic[3]", "c_stab[5]"}; returns the position of the
// gate text (after ") ") in *gate_pos.  Throws std::runtime_error on bad syntax.
std::vector<std::string> parse_if_condition(const std::string& line,
                                            size_t* gate_pos);
