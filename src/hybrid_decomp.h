// hybrid_decomp.h — [magic fork, M3] stabilizer quasi-probability decompositions
// of gadget resource states, used by hybrid PBC (Task 2) to replace a gadget's
// magic qubits by "virtual" stabilizer qubits:
//
//     rho_K = sum_j w_j |s_j><s_j|,   l1 = sum_j |w_j|  (minimal = robustness)
//
// A sample draws j with probability |w_j| / l1, prepares |s_j> on the virtual
// qubits, and is reweighted by sign(w_j) * l1.  Samples needed ~ prod l1^2.
//
//   T, T†   : l1 = sqrt 2   (hand-coded; T exactly as in PBC_cpp_opt)
//   CS, CS† : l1 = 11/5     (generated, tools/stab_decomp.py)
//   CCZ     : l1 = 23/9     (generated)

#pragma once

#include "gadgets.h"

#include <string>
#include <vector>

struct PrepGate {
    char op;   // 'h', 's' or 'c' (cx)
    int a;     // gadget-local qubit (control for cx)
    int b;     // cx target, else -1
};

struct StabTerm {
    double w;
    std::vector<PrepGate> prep;   // |s_j> = prep |0..0>
};

// Generated tables ("cs", "csdg", "ccz"); see hybrid_decomp_table.cpp.
const std::vector<StabTerm>& stab_decomposition_table(const char* name);

struct VirtualDecomp {
    std::vector<double> weights;              // w_j
    std::vector<double> probs;                // sampling weights (∝ |w_j|)
    std::vector<std::vector<PrepGate>> preps; // preparation circuits
    double l1;                                // sum |w_j|
    double l1_sq;                             // l1^2 (exactly 2 for T/T†)
};

const VirtualDecomp& virtual_decomp(GadgetKind kind);

// Sampling-cost growth per magic qubit saved: l1^(2/size).
// T/T†: 2, CS/CS†: 2.2, CCZ: (23/9)^(2/3) ≈ 1.869.
double virtual_cost_per_qubit(GadgetKind kind);

// QASM lines preparing term `choice` of `kind` on q_stab[first .. first+size).
std::vector<std::string> virtual_prep_lines(GadgetKind kind, int choice, int first);
