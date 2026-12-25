// SPDX-License-Identifier: MIT
// nf_tree.h — PBC normal-form tree and free-gadget removal.
//
// C++ implementation of the two results that F. C. R. Peres's PACTS implements
// (github.com/fcrperes/PACTS; Peres, Ipek, Lovsted, Nevin, Broadbent, arXiv:2610.30315;
// MIT License, see THIRD_PARTY_NOTICES.md):
//   * Theorem 1 (normal form): every branch of the PBC tree is the all-zero reference
//     branch conjugated by phase gates on the magic qubits of earlier quantum gadget
//     outcomes, so the whole tree follows from one compile of the reference branch;
//   * Propositions 3-4 (free virtual qubits): a magic qubit that is only ever measured
//     in Z can be removed at no sampling cost.
// build_nf_tree() is a port of PACTS compile_branch() (same pivot rule, same
// post-selection of anti-commuting gadget outcomes to 0, same sign bookkeeping), plus the
// adaptive layers / dependency depth that PACTS does not print.
//
// Free gadgets are found by a rank test on the reference raw tableau and DELETED from the
// gadgetized circuit (review REVIEW_2610.30315_2026-12-03.md §5; ours, not lit-checked):
//   gadget k is free  <=>  its magic X-column lies in the column span of the data X-block,
//   with rows of already-freed gadgets ignored (closure = iterated deletion);
//   a free T/T† gate can be deleted without changing the output law.
// S1 scope: T/T† gadgets only, no rotations (see PLAN_2b_nf_free.md).

#pragma once

#include "pauli_operator.h"
#include "qasm_parser.h"

#include <set>
#include <string>
#include <vector>

struct NfTree {
    int q_count = 0, t_count = 0;          // registers of the compiled circuit
    int n_gadget_meas = 0;                 // gadget measurements (= t for T/T†)
    std::vector<PauliOperator> raw;        // reference raw Paulis: gadgets, then readouts
                                           // (measurement indices below use this order)
    std::vector<std::string> types;        // per measurement: "a", "q", "d1", "d2"
    std::vector<PauliOperator> quantum;    // quantum Paulis (full q+t vectors), in order
    std::vector<int> pipc;                 // measurement index of each quantum Pauli
    std::vector<int> branchers;            // gadget measurements that are quantum
    std::vector<int> corr_qubit;           // per brancher: magic qubit of its phase gate
    std::vector<char> corr_is_sdg;         // per brancher: 1 = S† on magic (T), 0 = S (T†)
    std::vector<std::vector<int>> signs;   // per measurement: sign dependences (sorted)
    std::vector<std::vector<std::string>> correlats;  // d2: generator indices then "+"/"-"
    std::vector<int> pseudo;               // d1 outcomes (0 elsewhere)
    int A = 0, D = 0, r = 0;               // anti-commuting, d1+d2, quantum
    int layers = 0;                        // adaptive layers, contiguous (paper's definition)
    int depth_dag = 0;                     // longest chain of the dependency DAG

    // Magic-register part of quantum Pauli i as "+XZIY..." (sign first).
    std::string magic_string(int i) const;
};

// Reference raw Paulis of a gadgetized circuit (if-lines = corrections are skipped, so all
// gadget outcomes are 0).  One row per measure line, in circuit order.
std::vector<PauliOperator> reference_raw_paulis(const MsiResult& msi);

// Normal-form tree.  Throws TOnlyPathError("--nf-tree") unless every block is T/T†.
NfTree build_nf_tree(const MsiResult& msi);

// Write the tree in a format close to PACTS's PBC_tree_info.txt (Python indexing).
void write_nf_tree(const NfTree& tree, const std::string& path);

// Free gadgets (magic-qubit indices, sorted) by the rank closure.  Empty if there are
// rotations or reduced blocks.  [2b S3] Blocks may be T, T†, CS, CS† or CCZ: the closure
// removes the rows of free T/T† gadgets only (deletion); once no further T/T† is free, the
// free qubits of CS/CCZ blocks are added to the result (tested on that reduced tableau).
std::vector<int> free_gadgets(const MsiResult& msi);

// Delete the given T/T† gadgets (magic-qubit indices) from the gadgetized circuit:
// gadget CNOT, measure line and if-lines go; q_magic/c_magic are renumbered and every
// count of MsiResult is updated.
MsiResult delete_gadgets(const MsiResult& msi, const std::vector<int>& magic_indices);

// [2b S3] Replace every CS/CS†/CCZ block with a free magic qubit by Clifford operations:
// a Z measurement of each free wire (fresh q_stab qubit in |0>, measured into c_aux) and the
// gate restricted to the outcomes (S/S† or CZ or Z, conditioned on the c_aux bits).  The
// whole block leaves the magic register.  Proof: report §8 / S2_theory_2026-12-03/RESULTS.md.
MsiResult reduce_blocks(const MsiResult& msi, const std::vector<int>& magic_indices);

// Convenience: free_gadgets + delete_gadgets, iterated until no T/T† gadget is free, then
// reduce_blocks on the free CS/CCZ qubits that remain.  removed (if non-null) receives the
// ORIGINAL magic indices of the deleted T/T† gadgets; block counts go to MsiResult.
MsiResult remove_free_gadgets(const MsiResult& msi, std::vector<int>* removed = nullptr);
