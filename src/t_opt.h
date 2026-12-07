// t_opt.h — T-count optimizer for Clifford+T circuits.
// [OPT FORK] Pre-PBC pass: commutes T/T† through compatible Cliffords,
// merges accumulated phases, and removes unobservable phases before measurement.

#pragma once

#include <string>
#include <vector>

// Reduce T-gate count by commuting T/Tdg through compatible Clifford gates
// and merging/cancelling accumulated phase exponents (mod 8).
//
// Operates on the post-verification circuit (registers already renamed to
// q_stab/c_stab) BEFORE magic-state injection.  Modifies circuit_list in
// place and updates t_count to the new value.
//
// [magic fork, 2026-12-02] Also merges arbitrary-angle rotations "rz(theta) q_stab[i];"
// on the same qubit with each other and with T/T† (same commutation rules), emits the
// sum as Clifford+T when it is a multiple of pi/4, and drops a rotation that cannot
// affect the output (before a measurement of its qubit, on a qubit never measured, or
// on a qubit still in |0>).  Circuits without rotations are optimized exactly as before.
//
// Returns the number of T/Tdg gates removed.
int optimize_t_count(std::vector<std::string>& circuit_list, int& t_count);
