// onewqc.h — 1WQC pre-compilation: dependency analysis, layer assignment,
// and measurement reordering for the PBC compiler.
// Implements Session A of the pre-compilation plan (Peres & Galvão,
// arXiv:2408.04007v2, Section III).

#pragma once

#include <string>
#include <vector>

// ---------- Processing order ----------

enum class ProcessingOrder { O1, O2, O3 };

// ---------- Gadget info ----------
// Information about each T-gadget in the MSI circuit.

struct GadgetInfo {
    int gadget_index;                     // k (0-based)
    int stab_qubit;                       // which q_stab qubit the CX targets
    std::string measure_line;             // e.g. "measure q_magic[0] -> c_magic[0];\n"
    int measure_line_index;               // index in circuit_list
    std::vector<std::string> if_lines;    // the conditional gate strings
    std::vector<int> if_line_indices;     // indices of "if(c_magic[k]...)" lines
    bool is_tdg;                          // T-dagger gadget? (3 if-lines instead of 1)
};

// ---------- Computational measurement info ----------

struct CompMeasInfo {
    int stab_qubit;                       // j
    std::string measure_line;             // e.g. "measure q_stab[0] -> c_stab[0];\n"
    int measure_line_index;               // index in circuit_list
    std::vector<int> depends_on_gadgets;  // which gadget outcomes affect this CM
};

// ---------- Layer assignment ----------

struct LayerAssignment {
    std::vector<int> gadget_layer;        // layer[k] for GM_k
    std::vector<int> comp_meas_layer;     // layer index for each CM
    int num_layers;
};

// ---------- Measurement ordering ----------

struct MeasurementOrder {
    // Measurement line strings in processing order (robust to V-line insertions).
    std::vector<std::string> order;
    // For each entry, the associated if-line strings to process.
    std::vector<std::vector<std::string>> if_lines_per_measurement;
    // Whether each measurement is a gadget measurement (true) or computational (false).
    std::vector<bool> is_gadget;
};

// ---------- Functions ----------

// Walk through circuit_list, identify each T-gadget and its components.
std::vector<GadgetInfo> extract_gadget_info(
    const std::vector<std::string>& circuit_list,
    int q_count, int t_count);

// Identify each computational measurement and its gadget dependencies.
std::vector<CompMeasInfo> extract_comp_meas_info(
    const std::vector<std::string>& circuit_list,
    int q_count, int t_count,
    const std::vector<GadgetInfo>& gadgets);

// Build a dependency DAG among gadgets and assign layers via topological sort.
LayerAssignment compute_layers(
    const std::vector<GadgetInfo>& gadgets,
    const std::vector<CompMeasInfo>& comp_meas,
    int t_count);

// Build the measurement processing order for a given strategy.
MeasurementOrder build_measurement_order(
    const std::vector<GadgetInfo>& gadgets,
    const std::vector<CompMeasInfo>& comp_meas,
    const LayerAssignment& layers,
    ProcessingOrder order);
