// onewqc.cpp — 1WQC pre-compilation: dependency analysis, layer assignment,
// and measurement reordering for the PBC compiler.
// Implements Session A of the pre-compilation plan.

#include "onewqc.h"

#include <algorithm>
#include <cassert>
#include <map>
#include <numeric>
#include <queue>

// ---------- helpers ----------

static bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

// Parse "q_stab[3]" or "q_magic[0]" → extract the integer index.
static int parse_qubit_index(const std::string& line, const std::string& reg) {
    auto pos = line.find(reg + "[");
    if (pos == std::string::npos) return -1;
    auto lb = line.find('[', pos);
    auto rb = line.find(']', lb);
    return std::stoi(line.substr(lb + 1, rb - lb - 1));
}

// ---------- extract_gadget_info ----------

std::vector<GadgetInfo> extract_gadget_info(
        const std::vector<std::string>& circuit_list,
        int /*q_count*/, int t_count) {

    std::vector<GadgetInfo> gadgets;
    gadgets.reserve(t_count);

    for (int idx = 0; idx < static_cast<int>(circuit_list.size()); ++idx) {
        const auto& line = circuit_list[idx];

        // Look for "measure q_magic[k] -> c_magic[k];"
        if (!starts_with(line, "measure q_magic[")) continue;

        int k = parse_qubit_index(line, "q_magic");
        assert(k >= 0 && k < t_count);

        GadgetInfo gi;
        gi.gadget_index = k;
        gi.measure_line = line;
        gi.measure_line_index = idx;

        // Find the preceding "cx q_stab[j],q_magic[k]" to determine stab_qubit.
        gi.stab_qubit = -1;
        std::string target = "q_magic[" + std::to_string(k) + "]";
        for (int prev = idx - 1; prev >= 0; --prev) {
            if (starts_with(circuit_list[prev], "cx ") &&
                circuit_list[prev].find(target) != std::string::npos) {
                gi.stab_qubit = parse_qubit_index(circuit_list[prev], "q_stab");
                break;
            }
        }
        assert(gi.stab_qubit >= 0);

        // Collect subsequent if(c_magic[k]==1) lines.
        std::string if_prefix = "if(c_magic[" + std::to_string(k) + "]==1)";
        for (int j = idx + 1; j < static_cast<int>(circuit_list.size()); ++j) {
            if (starts_with(circuit_list[j], if_prefix)) {
                gi.if_lines.push_back(circuit_list[j]);
                gi.if_line_indices.push_back(j);
            } else if (!circuit_list[j].empty()) {
                // Stop at first non-matching non-blank line after the if-block.
                // But if-lines might not be contiguous with the measure due to
                // other gadgets interleaved. Keep scanning.
                // Actually, in the MSI format, if-lines are always immediately
                // after the measure line. So break on the first non-if line.
                break;
            }
        }

        gi.is_tdg = (gi.if_lines.size() == 3);

        gadgets.push_back(std::move(gi));
    }

    return gadgets;
}

// ---------- extract_comp_meas_info ----------

std::vector<CompMeasInfo> extract_comp_meas_info(
        const std::vector<std::string>& circuit_list,
        int q_count, int t_count,
        const std::vector<GadgetInfo>& gadgets) {

    std::vector<CompMeasInfo> comp_meas;

    for (int idx = 0; idx < static_cast<int>(circuit_list.size()); ++idx) {
        const auto& line = circuit_list[idx];

        // Look for "measure q_stab[j] -> c_stab[...];"
        if (!starts_with(line, "measure q_stab[")) continue;

        int j = parse_qubit_index(line, "q_stab");

        CompMeasInfo cm;
        cm.stab_qubit = j;
        cm.measure_line = line;
        cm.measure_line_index = idx;

        // Determine which gadgets affect this CM.  A GM's resolved if-lines
        // (conditional S gates on qubit q) can affect CM j's Pauli if the
        // back-propagated Pauli has a component on qubit q at the if-line
        // position.  We approximate this by computing which qubits are
        // "reachable" from CM j's measurement qubit via CX gates between
        // the if-line and the CM.  If GM k's stab_qubit is reachable, the
        // GM's if-line can change the Pauli, creating a dependency.
        for (const auto& g : gadgets) {
            // Check that the gadget's if-lines appear before this CM
            bool before_cm = false;
            int earliest_if = idx;
            for (int if_idx : g.if_line_indices) {
                if (if_idx < idx) {
                    before_cm = true;
                    if (if_idx < earliest_if)
                        earliest_if = if_idx;
                }
            }
            if (!before_cm) continue;

            // Compute qubit reachability from CM's qubit backward through
            // CX gates between the if-line and the CM.  Conservative: for
            // each CX touching a reachable qubit, add the other qubit.
            std::vector<bool> reachable(q_count + t_count, false);
            reachable[j] = true;
            // Scan backward from CM to if-line (back-propagation direction)
            for (int ci = idx - 1; ci >= earliest_if; --ci) {
                const auto& cline = circuit_list[ci];
                if (!starts_with(cline, "cx ")) continue;
                int qa = parse_qubit_index(cline, "q_stab");
                int qb = -1;
                // Second operand could be q_stab or q_magic
                auto comma = cline.find(',');
                if (comma != std::string::npos) {
                    std::string rest = cline.substr(comma + 1);
                    int si = parse_qubit_index(rest, "q_stab");
                    if (si >= 0) qb = si;
                    else {
                        int mi = parse_qubit_index(rest, "q_magic");
                        if (mi >= 0) qb = q_count + mi;
                    }
                    // Also handle first operand being q_magic
                    if (qa < 0) {
                        int mi = parse_qubit_index(cline, "q_magic");
                        if (mi >= 0) qa = q_count + mi;
                    }
                }
                if (qa >= 0 && qb >= 0) {
                    if (reachable[qa] || reachable[qb]) {
                        reachable[qa] = true;
                        reachable[qb] = true;
                    }
                }
            }

            // If the GM's stab_qubit is reachable, the if-line affects this CM.
            if (reachable[g.stab_qubit]) {
                cm.depends_on_gadgets.push_back(g.gadget_index);
            }
        }

        comp_meas.push_back(std::move(cm));
    }

    return comp_meas;
}

// ---------- compute_layers ----------

LayerAssignment compute_layers(
        const std::vector<GadgetInfo>& gadgets,
        const std::vector<CompMeasInfo>& comp_meas,
        int t_count) {

    LayerAssignment la;
    la.gadget_layer.resize(t_count, 0);

    // Build a DAG among gadgets: GM_k2 depends on GM_k1 if:
    //   - Both act on the same q_stab qubit, AND
    //   - GM_k1 appears earlier in the circuit (lower measure_line_index)
    // Since gadgets are found in circuit order, for same-qubit gadgets
    // the earlier one has a lower gadget_index in our vector.

    // Group gadgets by stab_qubit, maintaining circuit order.
    // adj[k] = list of gadgets that depend on gadget k.
    std::vector<std::vector<int>> adj(t_count);
    std::vector<int> in_degree(t_count, 0);

    // Build adjacency: for each pair of gadgets on the same qubit,
    // the earlier one must precede the later one.
    // Group by stab_qubit first.
    std::vector<std::vector<int>> qubit_gadgets; // gadget indices per stab qubit
    {
        int max_q = 0;
        for (const auto& g : gadgets)
            if (g.stab_qubit > max_q) max_q = g.stab_qubit;
        qubit_gadgets.resize(max_q + 1);
        for (const auto& g : gadgets)
            qubit_gadgets[g.stab_qubit].push_back(g.gadget_index);
    }

    for (const auto& group : qubit_gadgets) {
        // group is already in circuit order (gadgets extracted in order)
        for (int i = 0; i + 1 < static_cast<int>(group.size()); ++i) {
            int from = group[i];
            int to = group[i + 1];
            adj[from].push_back(to);
            in_degree[to]++;
        }
    }

    // Topological sort + longest-path layer assignment.
    // layer[k] = longest path from any source to k.
    std::queue<int> ready;
    for (int k = 0; k < t_count; ++k) {
        if (in_degree[k] == 0) {
            la.gadget_layer[k] = 0;
            ready.push(k);
        }
    }

    while (!ready.empty()) {
        int k = ready.front();
        ready.pop();
        for (int next : adj[k]) {
            la.gadget_layer[next] = std::max(la.gadget_layer[next],
                                             la.gadget_layer[k] + 1);
            if (--in_degree[next] == 0)
                ready.push(next);
        }
    }

    // Each CM's layer = 1 + max(layers of its dependent GMs).
    // CMs with no gadget dependencies go in layer 0.
    la.comp_meas_layer.resize(comp_meas.size(), 0);
    int max_layer = 0;
    for (int i = 0; i < static_cast<int>(comp_meas.size()); ++i) {
        if (comp_meas[i].depends_on_gadgets.empty()) {
            la.comp_meas_layer[i] = 0;
        } else {
            int max_dep_layer = 0;
            for (int gk : comp_meas[i].depends_on_gadgets) {
                max_dep_layer = std::max(max_dep_layer, la.gadget_layer[gk]);
            }
            la.comp_meas_layer[i] = max_dep_layer + 1;
        }
        max_layer = std::max(max_layer, la.comp_meas_layer[i]);
    }
    for (int k = 0; k < t_count; ++k)
        max_layer = std::max(max_layer, la.gadget_layer[k]);

    la.num_layers = max_layer + 1;

    return la;
}

// ---------- build_measurement_order ----------

MeasurementOrder build_measurement_order(
        const std::vector<GadgetInfo>& gadgets,
        const std::vector<CompMeasInfo>& comp_meas,
        const LayerAssignment& layers,
        ProcessingOrder order) {

    MeasurementOrder mo;

    auto emit_gadget = [&](int k) {
        const auto& g = gadgets[k];
        mo.order.push_back(g.measure_line);
        mo.if_lines_per_measurement.push_back(g.if_lines);
        mo.is_gadget.push_back(true);
    };

    auto emit_comp_meas = [&](int cm_idx) {
        const auto& cm = comp_meas[cm_idx];
        mo.order.push_back(cm.measure_line);
        mo.if_lines_per_measurement.push_back({});  // CMs have no if-lines
        mo.is_gadget.push_back(false);
    };

    int t_count = static_cast<int>(gadgets.size());
    int n_cm = static_cast<int>(comp_meas.size());

    if (order == ProcessingOrder::O1) {
        // O1: Interleave GM/CM pairs for weight optimization.
        // Process gadgets in topological order (sorted by layer, then circuit order).
        // After each GM, emit any CMs whose dependencies are now all satisfied.

        // Sort gadgets by (layer, circuit_order).
        std::vector<int> gm_order(t_count);
        std::iota(gm_order.begin(), gm_order.end(), 0);
        std::sort(gm_order.begin(), gm_order.end(), [&](int a, int b) {
            if (layers.gadget_layer[a] != layers.gadget_layer[b])
                return layers.gadget_layer[a] < layers.gadget_layer[b];
            return gadgets[a].measure_line_index < gadgets[b].measure_line_index;
        });

        // Track which gadgets have been processed.
        std::vector<bool> gm_done(t_count, false);
        std::vector<bool> cm_done(n_cm, false);

        // Emit CMs with no dependencies first (layer 0 CMs).
        for (int i = 0; i < n_cm; ++i) {
            if (comp_meas[i].depends_on_gadgets.empty()) {
                emit_comp_meas(i);
                cm_done[i] = true;
            }
        }

        for (int k : gm_order) {
            emit_gadget(k);
            gm_done[k] = true;

            // Check if any CMs are now fully satisfied.
            for (int i = 0; i < n_cm; ++i) {
                if (cm_done[i]) continue;
                bool all_deps_done = true;
                for (int dep : comp_meas[i].depends_on_gadgets) {
                    if (!gm_done[dep]) { all_deps_done = false; break; }
                }
                if (all_deps_done) {
                    emit_comp_meas(i);
                    cm_done[i] = true;
                }
            }
        }

        // Any remaining CMs (shouldn't happen if dependencies are correct).
        for (int i = 0; i < n_cm; ++i) {
            if (!cm_done[i]) emit_comp_meas(i);
        }

    } else if (order == ProcessingOrder::O2) {
        // O2: All GMs layer by layer, then all CMs layer by layer.
        // This prioritizes depth reduction.

        int num_layers = layers.num_layers;

        // Emit all GMs, layer by layer.
        for (int l = 0; l < num_layers; ++l) {
            for (int k = 0; k < t_count; ++k) {
                if (layers.gadget_layer[k] == l)
                    emit_gadget(k);
            }
        }

        // Emit all CMs, layer by layer.
        for (int l = 0; l < num_layers; ++l) {
            for (int i = 0; i < n_cm; ++i) {
                if (layers.comp_meas_layer[i] == l)
                    emit_comp_meas(i);
            }
        }

    } else {
        // O3: Per-layer interleaving — GM_ℓ then CM_ℓ for each layer.

        int num_layers = layers.num_layers;

        for (int l = 0; l < num_layers; ++l) {
            // Emit layer-l GMs.
            for (int k = 0; k < t_count; ++k) {
                if (layers.gadget_layer[k] == l)
                    emit_gadget(k);
            }
            // Emit layer-l CMs.
            for (int i = 0; i < n_cm; ++i) {
                if (layers.comp_meas_layer[i] == l)
                    emit_comp_meas(i);
            }
        }
    }

    return mo;
}
