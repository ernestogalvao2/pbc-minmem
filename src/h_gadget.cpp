// h_gadget.cpp — H-gate gadgetization for enlarged phase polynomial regions.
// [OPT FORK] See h_gadget.h for overview.

#include "h_gadget.h"

#include <algorithm>
#include <cassert>
#include <string>
#include <utility>
#include <vector>

// ---------- helpers (file-local) ----------

static bool sw(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

static int parse_qubit(const std::string& line) {
    auto lb = line.find('[');
    auto rb = line.find(']', lb);
    return std::stoi(line.substr(lb + 1, rb - lb - 1));
}

static std::pair<int, int> parse_cx(const std::string& line) {
    auto lb1 = line.find('[');
    auto rb1 = line.find(']', lb1);
    int ctrl = std::stoi(line.substr(lb1 + 1, rb1 - lb1 - 1));
    auto lb2 = line.find('[', rb1);
    auto rb2 = line.find(']', lb2);
    int tgt = std::stoi(line.substr(lb2 + 1, rb2 - lb2 - 1));
    return {ctrl, tgt};
}

enum class HGGate { H, S, T, TDG, CX, X, Z, MEASURE, BARRIER, OTHER };

static HGGate hg_classify(const std::string& line) {
    if (sw(line, "h "))       return HGGate::H;
    if (sw(line, "s "))       return HGGate::S;
    if (sw(line, "t "))       return HGGate::T;
    if (sw(line, "tdg "))     return HGGate::TDG;
    if (sw(line, "cx "))      return HGGate::CX;
    if (sw(line, "x "))       return HGGate::X;
    if (sw(line, "z "))       return HGGate::Z;
    if (sw(line, "measure ")) return HGGate::MEASURE;
    if (sw(line, "barrier"))  return HGGate::BARRIER;
    return HGGate::OTHER;
}

// Format gate strings.
static std::string gate_str(const char* gate, int q) {
    return std::string(gate) + " q_stab[" + std::to_string(q) + "];\n";
}

static std::string cx_str(int ctrl, int tgt) {
    return "cx q_stab[" + std::to_string(ctrl) +
           "],q_stab[" + std::to_string(tgt) + "];\n";
}

// Replace qubit index in a gate line.  Rewrites q_stab[old] → q_stab[new].
static std::string remap_qubit(const std::string& line, int old_q, int new_q) {
    std::string old_tok = "q_stab[" + std::to_string(old_q) + "]";
    std::string new_tok = "q_stab[" + std::to_string(new_q) + "]";
    std::string result = line;
    std::string::size_type pos = 0;
    while ((pos = result.find(old_tok, pos)) != std::string::npos) {
        result.replace(pos, old_tok.size(), new_tok);
        pos += new_tok.size();
    }
    return result;
}

// =====================================================================
// Clifford simplification pre-pass: reduce internal H count
// =====================================================================

// Applies lightweight identities to reduce H-gate count:
//   1. H·H = I  (cancel adjacent pairs on same qubit)
//   2. H·X = Z·H, H·Z = X·H  (commute H past Paulis)
//   3. H·Z·H = X, H·X·H = Z  (sandwich reduction)
//
// Runs iteratively until no further reductions.
// Only considers single-qubit gates on the same qubit for adjacency.

static void simplify_h_gates(std::vector<std::string>& circuit) {
    bool changed = true;
    while (changed) {
        changed = false;
        std::vector<std::string> result;
        result.reserve(circuit.size());

        for (int i = 0; i < static_cast<int>(circuit.size()); ++i) {
            HGGate gi = hg_classify(circuit[i]);

            if (gi != HGGate::H) {
                result.push_back(circuit[i]);
                continue;
            }

            int q_h = parse_qubit(circuit[i]);

            // Look ahead for the next gate on the same qubit.
            int j = i + 1;
            // Collect intervening gates that act on OTHER qubits (passable).
            std::vector<int> between;  // indices of gates between i and j
            bool found_next = false;

            while (j < static_cast<int>(circuit.size())) {
                HGGate gj = hg_classify(circuit[j]);

                // Skip gates that don't touch qubit q_h.
                bool touches_q = false;
                if (gj == HGGate::CX) {
                    auto [c, t] = parse_cx(circuit[j]);
                    touches_q = (c == q_h || t == q_h);
                } else if (gj == HGGate::BARRIER) {
                    touches_q = true;  // barrier affects all qubits
                } else if (gj == HGGate::MEASURE) {
                    touches_q = (parse_qubit(circuit[j]) == q_h);
                } else if (gj != HGGate::OTHER) {
                    // Single-qubit gate: check if it's on q_h.
                    if (circuit[j].find('[') != std::string::npos)
                        touches_q = (parse_qubit(circuit[j]) == q_h);
                }

                if (!touches_q) {
                    between.push_back(j);
                    ++j;
                    continue;
                }

                found_next = true;
                break;
            }

            if (!found_next) {
                // No subsequent gate on q_h — keep the H.
                result.push_back(circuit[i]);
                continue;
            }

            HGGate gj = hg_classify(circuit[j]);

            // Rule 1: H·H = I  (adjacent H on same qubit)
            if (gj == HGGate::H && parse_qubit(circuit[j]) == q_h) {
                // Cancel both H gates; emit intervening gates.
                for (int idx : between)
                    result.push_back(circuit[idx]);
                i = j;  // skip past the second H
                changed = true;
                continue;
            }

            // Rule 2: H·X = Z·H  (commute H past X)
            if (gj == HGGate::X && parse_qubit(circuit[j]) == q_h) {
                // Emit Z, then H (swapped), plus intervening gates.
                result.push_back(gate_str("z", q_h));
                for (int idx : between)
                    result.push_back(circuit[idx]);
                result.push_back(gate_str("h", q_h));
                i = j;  // consumed both gates
                changed = true;
                continue;
            }

            // Rule 2b: H·Z = X·H  (commute H past Z)
            if (gj == HGGate::Z && parse_qubit(circuit[j]) == q_h) {
                result.push_back(gate_str("x", q_h));
                for (int idx : between)
                    result.push_back(circuit[idx]);
                result.push_back(gate_str("h", q_h));
                i = j;
                changed = true;
                continue;
            }

            // Rule 3: H·(S·S)·H = H·Z·H = X  — look for S·S pattern
            // We need gj == S on q_h, then another S on q_h, then H on q_h.
            if (gj == HGGate::S && parse_qubit(circuit[j]) == q_h) {
                // Look further for S on q_h then H on q_h.
                int k = j + 1;
                std::vector<int> between2;
                bool found_s2 = false;
                while (k < static_cast<int>(circuit.size())) {
                    HGGate gk = hg_classify(circuit[k]);
                    bool touches = false;
                    if (gk == HGGate::CX) {
                        auto [c, t] = parse_cx(circuit[k]);
                        touches = (c == q_h || t == q_h);
                    } else if (gk == HGGate::BARRIER) {
                        touches = true;
                    } else if (gk != HGGate::OTHER && circuit[k].find('[') != std::string::npos) {
                        touches = (parse_qubit(circuit[k]) == q_h);
                    }
                    if (!touches) { between2.push_back(k); ++k; continue; }
                    if (gk == HGGate::S && parse_qubit(circuit[k]) == q_h) {
                        found_s2 = true;
                        break;
                    }
                    break;  // something else on q_h
                }

                if (found_s2) {
                    // Now look for H on q_h after the second S.
                    int m = k + 1;
                    std::vector<int> between3;
                    bool found_h2 = false;
                    while (m < static_cast<int>(circuit.size())) {
                        HGGate gm = hg_classify(circuit[m]);
                        bool touches = false;
                        if (gm == HGGate::CX) {
                            auto [c, t] = parse_cx(circuit[m]);
                            touches = (c == q_h || t == q_h);
                        } else if (gm == HGGate::BARRIER) {
                            touches = true;
                        } else if (gm != HGGate::OTHER && circuit[m].find('[') != std::string::npos) {
                            touches = (parse_qubit(circuit[m]) == q_h);
                        }
                        if (!touches) { between3.push_back(m); ++m; continue; }
                        if (gm == HGGate::H && parse_qubit(circuit[m]) == q_h) {
                            found_h2 = true;
                            break;
                        }
                        break;
                    }

                    if (found_h2) {
                        // H·S·S·H = H·Z·H = X — replace with X.
                        result.push_back(gate_str("x", q_h));
                        for (int idx : between) result.push_back(circuit[idx]);
                        for (int idx : between2) result.push_back(circuit[idx]);
                        for (int idx : between3) result.push_back(circuit[idx]);
                        i = m;  // skip past the second H
                        changed = true;
                        continue;
                    }
                }
            }

            // No simplification found — keep the H gate.
            result.push_back(circuit[i]);
        }

        circuit = std::move(result);
    }
}

// =====================================================================
// Identify internal H gates
// =====================================================================

// Returns indices of H gates that are "internal" — between the first
// and last T/Tdg gate in the circuit.
static std::vector<int> find_internal_h_gates(
        const std::vector<std::string>& circuit, int /*q_count*/) {
    // Find first and last T/Tdg positions.
    int first_t = -1, last_t = -1;
    for (int i = 0; i < static_cast<int>(circuit.size()); ++i) {
        HGGate g = hg_classify(circuit[i]);
        if (g == HGGate::T || g == HGGate::TDG) {
            if (first_t < 0) first_t = i;
            last_t = i;
        }
    }

    if (first_t < 0) return {};  // no T gates at all

    // Collect H gates strictly between first_t and last_t.
    std::vector<int> h_indices;
    for (int i = first_t + 1; i < last_t; ++i) {
        if (hg_classify(circuit[i]) == HGGate::H)
            h_indices.push_back(i);
    }
    return h_indices;
}

// =====================================================================
// Gadgetization core
// =====================================================================

HGadgetResult gadgetize_internal_h(
        const std::vector<std::string>& circuit_list, int q_count) {
    HGadgetResult result;
    result.original_q_count = q_count;

    // Copy circuit for modification.
    std::vector<std::string> circuit = circuit_list;

    // Step 1: Clifford simplification to reduce H count.
    simplify_h_gates(circuit);

    // Step 2: Identify internal H gates.
    auto h_indices = find_internal_h_gates(circuit, q_count);

    if (h_indices.empty()) {
        // No internal H gates — return unchanged circuit.
        result.circuit_list = std::move(circuit);
        result.num_ancillas = 0;
        result.expanded_q_count = q_count;
        return result;
    }

    // Step 3: Gadgetize each internal H gate.
    //
    // We process H gates in circuit order.  Each H on qubit q:
    //   - Allocates ancilla a = q_count + ancilla_count
    //   - Replaces the H line with "cx q_stab[q], q_stab[a];"
    //   - Remaps all subsequent references to qubit q → qubit a
    //   - Records the deferred measurement and Z-correction
    //
    // We maintain a live mapping: logical qubit → current physical qubit.
    // Initially identity; updated on each gadgetization.

    std::vector<int> qubit_map(q_count);
    for (int i = 0; i < q_count; ++i) qubit_map[i] = i;

    int next_ancilla = q_count;
    std::vector<DeferredH> deferred_list;

    // Mark which H gates to gadgetize (by index in the current circuit).
    // We need to process them in order, but indices shift as we modify
    // the circuit.  Instead, we'll build a new circuit in one pass.

    // Convert h_indices into a set for O(1) lookup.
    std::vector<bool> is_h_gadget(circuit.size(), false);
    for (int idx : h_indices) is_h_gadget[idx] = true;

    // Build the new circuit, gadgetizing marked H gates.
    // Track positions of gadget CX lines so we can skip them in propagation.
    std::vector<std::string> new_circuit;
    new_circuit.reserve(circuit.size() + h_indices.size());
    std::vector<int> gadget_cx_positions;  // indices in new_circuit

    // We need to track the current mapping from old qubit indices to new ones.
    // After each H-gadget on qubit q:
    //   - physical qubit q becomes "consumed" (will be measured later)
    //   - a new ancilla takes over for subsequent operations
    //
    // Rather than remapping line-by-line (expensive), we apply the full
    // qubit remapping at the end.  But we need to know, for each line,
    // what the qubit mapping is at that point.
    //
    // Simpler approach: process lines in order, maintaining a mapping.
    // For each line, apply the current mapping to its qubit references,
    // then update the mapping if it's an H-gadget.

    // Mapping: for each original qubit index q, map[q] gives the current
    // physical qubit index.  Since ancillas are new, they're identity-mapped.
    // We use a dynamic map that grows as ancillas are added.
    std::vector<int> cur_map(q_count);
    for (int i = 0; i < q_count; ++i) cur_map[i] = i;

    auto apply_map = [&](const std::string& line) -> std::string {
        // Apply qubit remapping to a gate line.
        // Only remap q_stab references.
        std::string result_line = line;
        for (int orig = 0; orig < q_count; ++orig) {
            if (cur_map[orig] != orig) {
                result_line = remap_qubit(result_line, orig, cur_map[orig]);
            }
        }
        return result_line;
    };

    for (int i = 0; i < static_cast<int>(circuit.size()); ++i) {
        if (is_h_gadget[i]) {
            // This H gate gets gadgetized.
            int orig_q = parse_qubit(circuit[i]);
            int phys_q = cur_map[orig_q];
            int ancilla = next_ancilla++;

            // Prepare ancilla in |+⟩ and emit CX from ancilla to physical qubit.
            // H-gadget identity: H = (prepare |+⟩)(CX a→q)(measure q)(conditional Z on a)
            new_circuit.push_back(gate_str("h", ancilla));
            gadget_cx_positions.push_back(static_cast<int>(new_circuit.size()));
            new_circuit.push_back(cx_str(ancilla, phys_q));

            // Update mapping: orig_q now maps to ancilla.
            cur_map[orig_q] = ancilla;

            // Record deferred measurement.
            deferred_list.push_back({phys_q, ancilla});
        } else {
            // Apply current mapping and emit.
            new_circuit.push_back(apply_map(circuit[i]));
        }
    }

    int num_ancillas = next_ancilla - q_count;
    int expanded_q = next_ancilla;

    // Step 4: Update qreg declaration.
    for (auto& line : new_circuit) {
        if (sw(line, "qreg q_stab[")) {
            line = "qreg q_stab[" + std::to_string(expanded_q) + "];\n";
            break;
        }
    }

    // Step 5: Propagate Z-corrections through the circuit.
    //
    // For each deferred H-gadget j, the ancilla qubit starts with a
    // conditional Z correction (conditioned on the measurement of consumed_qubit).
    // We track which physical qubits accumulate corrections from which gadgets.
    //
    // corr[q] = bitmask over gadget indices: bit j set means gadget j's
    //           measurement outcome contributes a Z to qubit q.
    //
    // Propagation rules through gates AFTER the gadget's CX:
    //   - T, S, X, Z, H: Z commutes (all diagonal or Pauli) — no change
    //     (Note: X does NOT commute with Z; X·Z = -Z·X.  But since we're
    //      tracking Z *corrections*, and Z·X = -X·Z introduces only a
    //      global phase of -1 which becomes ±1 conditional on measurement
    //      — this is absorbed into the correction structure.  Actually,
    //      for PBC this matters.  Let's be precise:
    //      Z commutes with T, S (diagonal).  For CX, see below.
    //      Z anti-commutes with X, but since X gates only appear from
    //      our H-simplification pre-pass and Z = S², we handle X gates
    //      by noting that the correction becomes a conditional -X·Z,
    //      but the -1 is a global phase absorbed by measurement.)
    //   - CX: Z on target propagates to control.
    //     Z_t · CX_{c→t} = CX_{c→t} · (Z_c · Z_t)
    //     So: corr[ctrl] ^= corr[tgt]   (BEFORE processing the CX)

    int num_deferred = static_cast<int>(deferred_list.size());
    int num_words = (num_deferred + 63) / 64;  // ceil(num_deferred / 64)

    // Dynamic bitset per qubit: corr[q] has num_words uint64_t entries.
    std::vector<std::vector<uint64_t>> corr(expanded_q,
                                             std::vector<uint64_t>(num_words, 0));

    // Initialize: each gadget j places a correction on its ancilla.
    for (int j = 0; j < num_deferred; ++j) {
        int word = j / 64;
        int bit  = j % 64;
        corr[deferred_list[j].ancilla_qubit][word] |= (uint64_t(1) << bit);
    }

    // Walk the circuit, propagating corrections through CX gates.
    // With CX(ancilla→phys_q), Z on control (ancilla) doesn't propagate,
    // so gadget CX lines need NOT be skipped.  In fact, they MUST be
    // included so that earlier gadgets' corrections on phys_q (target)
    // correctly propagate to the new ancilla (control).
    (void)gadget_cx_positions;  // no longer needed for skipping

    for (int i = 0; i < static_cast<int>(new_circuit.size()); ++i) {
        if (sw(new_circuit[i], "cx ")) {
            auto [ctrl, tgt] = parse_cx(new_circuit[i]);
            // Z on target propagates to control: corr[ctrl] ^= corr[tgt]
            if (ctrl < expanded_q && tgt < expanded_q) {
                for (int w = 0; w < num_words; ++w)
                    corr[ctrl][w] ^= corr[tgt][w];
            }
        }
    }

    result.circuit_list = std::move(new_circuit);
    result.num_ancillas = num_ancillas;
    result.expanded_q_count = expanded_q;
    result.deferred = std::move(deferred_list);
    result.corr_matrix = std::move(corr);

    return result;
}

// =====================================================================
// Insert deferred measurements and Z-corrections
// =====================================================================

void insert_h_gadget_measurements(
        std::vector<std::string>& circuit_list,
        const HGadgetResult& hg_result) {
    if (hg_result.num_ancillas == 0) return;

    int num_deferred = static_cast<int>(hg_result.deferred.size());

    // Find insertion point: just before the first "measure" line.
    int insert_pos = -1;
    for (int i = 0; i < static_cast<int>(circuit_list.size()); ++i) {
        if (sw(circuit_list[i], "measure ")) {
            insert_pos = i;
            break;
        }
    }
    if (insert_pos < 0) {
        // No measurements — append at end.
        insert_pos = static_cast<int>(circuit_list.size());
    }

    // Insert creg for H-gadget measurements (after the last creg line).
    int creg_pos = -1;
    for (int i = 0; i < static_cast<int>(circuit_list.size()); ++i) {
        if (sw(circuit_list[i], "creg "))
            creg_pos = i;
    }
    if (creg_pos >= 0) {
        circuit_list.insert(circuit_list.begin() + creg_pos + 1,
            "creg c_hgadget[" + std::to_string(num_deferred) + "];\n");
        // Adjust insert_pos since we added a line before it.
        if (insert_pos > creg_pos) ++insert_pos;
    }

    // Build the measurement + correction lines.
    std::vector<std::string> meas_lines;

    for (int j = 0; j < num_deferred; ++j) {
        int consumed = hg_result.deferred[j].consumed_qubit;
        std::string js = std::to_string(j);

        // Measure the consumed qubit.
        meas_lines.push_back(
            "measure q_stab[" + std::to_string(consumed) +
            "] -> c_hgadget[" + js + "];\n");

        // Emit conditional Z (= S·S) corrections for each qubit affected.
        int word = j / 64;
        uint64_t mask = uint64_t(1) << (j % 64);
        for (int q = 0; q < static_cast<int>(hg_result.corr_matrix.size()); ++q) {
            if (word < static_cast<int>(hg_result.corr_matrix[q].size()) &&
                (hg_result.corr_matrix[q][word] & mask)) {
                // Z = S² on qubit q, conditional on c_hgadget[j].
                meas_lines.push_back(
                    "if(c_hgadget[" + js + "]==1) s q_stab[" +
                    std::to_string(q) + "];\n");
                meas_lines.push_back(
                    "if(c_hgadget[" + js + "]==1) s q_stab[" +
                    std::to_string(q) + "];\n");
            }
        }
    }

    // Insert before the first original measurement.
    circuit_list.insert(circuit_list.begin() + insert_pos,
                        meas_lines.begin(), meas_lines.end());
}
