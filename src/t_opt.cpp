// t_opt.cpp — T-count optimizer for Clifford+T circuits.
// [OPT FORK] Commutes T/T† through compatible Cliffords and merges phases.
//
// Algorithm: single forward pass over the gate list, maintaining a per-qubit
// phase accumulator (exponent mod 8).  T gates are absorbed into the
// accumulator; when a non-commuting gate is reached, the accumulator is
// flushed as the minimal gate sequence (at most one T/T† plus S gates).
//
// Commutation rules for T on qubit q:
//   - commutes past S on q (both diagonal)
//   - commutes past CX where q is the control
//   - does NOT commute past H on q, CX where q is the target, barrier
//   - phase before measure on q is unobservable (discarded)
//
// [magic fork, 2026-12-02] Arbitrary-angle rotations "rz(theta) q;" (phase gates
// P(theta) = diag(1, e^{i theta}); the parser has already turned multiples of pi/4 into
// Clifford+T) are merged too.  A rotation is absorbed into a real accumulator rot[q]
// next to the integer one, with the same commutation rules (it is diagonal).  When
// the accumulator is flushed, theta = rot[q] + phase[q] pi/4 is emitted as Clifford+T
// if it is a multiple of pi/4, otherwise as ONE "rz(theta) q;" (one ladder instead of
// several, and a T merged into a rotation is free: the ladder cost depends only on the
// dyadic order of theta, which adding a multiple of pi/4 does not raise).  A combined
// accumulator that holds a rotation is dropped (it is unobservable):
//   - before the measurement of q (as the T-only rule),
//   - at the end of the circuit (q is never measured),
//   - when q is still in |0> (only diagonal gates and CNOTs between qubits in |0> have
//     touched it; P(theta)|0> = |0>).
// Qubits whose accumulator holds no rotation keep the inherited T-only behaviour, so
// circuits without rotations give exactly the old output.

#include "t_opt.h"
#include "phase_poly.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

// ---------- helpers (file-local) ----------

static bool sw(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

enum class GateType { H, S, T, TDG, CX, MEASURE, BARRIER, RZ, OTHER };

static GateType classify(const std::string& line) {
    if (sw(line, "rz("))      return GateType::RZ;   // [magic fork] rotation P(theta)
    if (sw(line, "h "))       return GateType::H;
    if (sw(line, "s "))       return GateType::S;
    if (sw(line, "t "))       return GateType::T;
    if (sw(line, "tdg "))     return GateType::TDG;
    if (sw(line, "cx "))      return GateType::CX;
    if (sw(line, "measure ")) return GateType::MEASURE;
    if (sw(line, "barrier"))  return GateType::BARRIER;
    return GateType::OTHER;
}

// Extract qubit index from "gate q_stab[N]..." — returns the integer N.
static int parse_qubit(const std::string& line) {
    auto lb = line.find('[');
    auto rb = line.find(']', lb);
    return std::stoi(line.substr(lb + 1, rb - lb - 1));
}

// Extract (control, target) from "cx q_stab[A],q_stab[B];\n".
static std::pair<int, int> parse_cx(const std::string& line) {
    auto lb1 = line.find('[');
    auto rb1 = line.find(']', lb1);
    int ctrl = std::stoi(line.substr(lb1 + 1, rb1 - lb1 - 1));
    auto lb2 = line.find('[', rb1);
    auto rb2 = line.find(']', lb2);
    int tgt = std::stoi(line.substr(lb2 + 1, rb2 - lb2 - 1));
    return {ctrl, tgt};
}

// Emit the minimal gate sequence for a given phase exponent (mod 8) on qubit q.
//   0 → nothing, 1 → T, 2 → S, 3 → S T, 4 → S S,
//   5 → S S T, 6 → S S S, 7 → Tdg
static void flush_phase(int q, int exponent,
                        std::vector<std::string>& out) {
    exponent = ((exponent % 8) + 8) % 8;  // ensure positive mod
    if (exponent == 0) return;

    std::string qs = "q_stab[" + std::to_string(q) + "];\n";
    int num_s = exponent / 2;          // 0, 1, 2, or 3 S gates
    int leftover = exponent % 2;       // 0 or 1

    // Emit S gates first, then T if needed.  Exception: exponent 7 = Tdg.
    if (exponent == 7) {
        out.push_back("tdg " + qs);
        return;
    }
    for (int i = 0; i < num_s; ++i)
        out.push_back("s " + qs);
    if (leftover)
        out.push_back("t " + qs);
}

// [magic fork] Emit diag(1, e^{i theta}) on qubit q: Clifford+T if theta is a multiple
// of pi/4 (same tolerance as dyadic_angle in gadgets.cpp), else one rz line.
static void flush_angle(int q, double theta, std::vector<std::string>& out) {
    const double PI = 3.14159265358979323846;
    double r = std::fmod(theta, 2 * PI);
    if (r < 0) r += 2 * PI;
    const double x = r / PI * 4.0;                  // theta in units of pi/4
    const double k = std::nearbyint(x);
    if (std::abs(x - k) <= 1e-9 * std::max(1.0, std::abs(x))) {
        flush_phase(q, static_cast<int>(k) % 8, out);
        return;
    }
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", r);
    out.push_back("rz(" + std::string(buf) + ") q_stab[" + std::to_string(q) + "];\n");
}

// ---------- per-qubit pass (local commutation + merge) ----------

static int optimize_t_local(std::vector<std::string>& circuit_list, int& t_count) {
    // Determine qubit count from the qreg line.
    int num_qubits = 0;
    for (const auto& line : circuit_list) {
        if (sw(line, "qreg ")) {
            auto lb = line.find('[');
            auto rb = line.find(']', lb);
            num_qubits = std::stoi(line.substr(lb + 1, rb - lb - 1));
            break;
        }
    }
    if (num_qubits == 0) return 0;  // safety: nothing to optimize

    // Per-qubit phase accumulator (exponent mod 8).
    std::vector<int> phase(num_qubits, 0);
    // [magic fork] Rotation accumulator (radians), whether it holds a rotation, and
    // whether the qubit is still in |0> (product state).
    std::vector<double> rot(num_qubits, 0.0);
    std::vector<char> has_rot(num_qubits, 0), fresh(num_qubits, 1);

    std::vector<std::string> result;
    result.reserve(circuit_list.size());

    // Flush qubit q's accumulators before a gate that does not commute with them.
    auto flush = [&](int q) {
        if (has_rot[q]) {
            if (!fresh[q])                     // on |0> the diagonal gate is trivial
                flush_angle(q, rot[q] + phase[q] * (3.14159265358979323846 / 4), result);
        } else {
            flush_phase(q, phase[q], result);  // inherited T-only path
        }
        phase[q] = 0;
        rot[q] = 0.0;
        has_rot[q] = 0;
    };

    for (const auto& line : circuit_list) {
        GateType gt = classify(line);

        switch (gt) {
        case GateType::T: {
            int q = parse_qubit(line);
            phase[q] = (phase[q] + 1) % 8;
            break;  // absorbed — do not emit
        }
        case GateType::TDG: {
            int q = parse_qubit(line);
            phase[q] = (phase[q] + 7) % 8;
            break;  // absorbed
        }
        case GateType::S:
            // S commutes with accumulated T — leave in place
            result.push_back(line);
            break;

        case GateType::RZ: {                   // [magic fork] absorbed like T
            int q = parse_qubit(line);
            rot[q] += std::stod(line.substr(3));
            has_rot[q] = 1;
            break;
        }
        case GateType::H: {
            int q = parse_qubit(line);
            flush(q);
            fresh[q] = 0;
            result.push_back(line);
            break;
        }
        case GateType::CX: {
            auto [ctrl, tgt] = parse_cx(line);
            // T on control commutes past CX; T on target does not.
            flush(tgt);
            fresh[tgt] = fresh[tgt] && fresh[ctrl];   // CX |0>|0> = |0>|0>
            result.push_back(line);
            break;
        }
        case GateType::MEASURE: {
            int q = parse_qubit(line);
            // Phase before measurement is unobservable — discard.
            phase[q] = 0;
            rot[q] = 0.0;
            has_rot[q] = 0;
            result.push_back(line);
            break;
        }
        case GateType::BARRIER:
            // Flush all qubits at a barrier.
            for (int q = 0; q < num_qubits; ++q)
                flush(q);
            result.push_back(line);
            break;

        case GateType::OTHER:
            // [magic fork] Accumulated T phases are carried PAST unknown lines.
            // Valid only because every non-Clifford+T gate the parser accepts
            // (ccz, cs, csdg; ccx is expanded to h·ccz·h beforehand) is DIAGONAL
            // and so commutes with T.  A future non-diagonal gate type must
            // flush the phases of its qubits here.
            result.push_back(line);
            break;
        }
    }

    // Flush any remaining accumulated phases at end of circuit.  [magic fork] An
    // accumulator holding a rotation is on a qubit that is never measured: dropped.
    for (int q = 0; q < num_qubits; ++q)
        if (!has_rot[q])
            flush_phase(q, phase[q], result);

    // Recount T gates.
    int old_t = t_count;
    int new_t = 0;
    for (const auto& line : result) {
        if (sw(line, "t ") || sw(line, "tdg "))
            ++new_t;
    }
    t_count = new_t;

    circuit_list = std::move(result);
    return old_t - new_t;
}

// ---------- public API ----------

int optimize_t_count(std::vector<std::string>& circuit_list, int& t_count) {
    // Phase 1: cross-qubit cancellation via phase polynomial optimization.
    int removed = optimize_phase_poly(circuit_list, t_count);
    // Phase 2: per-qubit commutation, merge, and measure-discard.
    removed += optimize_t_local(circuit_list, t_count);
    return removed;
}
