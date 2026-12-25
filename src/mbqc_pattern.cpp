// mbqc_pattern.cpp — implementation of MbqcPattern::from_msi.
// [OPT FORK] Part of PBC_cpp_opt.

#include "mbqc_pattern.h"

#include <cassert>
#include <map>
#include <stdexcept>
#include <string>
#include "gadgets.h"

// ── helpers ──────────────────────────────────────────────────────────────────

static bool starts_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

// Parse the qubit index from a "measure q_stab[i]" or "measure q_magic[j]"
// line.  Returns (qubit_idx_in_total_system, if_qubit) where if_qubit is
// the q_stab index that will receive the conditional S correction, or -1 for
// plain output measurements.
//
// For T/T† gadgets the measure line is immediately preceded by a
// "cx q_stab[k],q_magic[j];" line that names the stab qubit.
// For plain output measurements there is no preceding CX and if_qubit = -1.
static int parse_measure_qubit(const std::string& line, int q_count) {
    auto lb  = line.find('[');
    auto rb  = line.find(']', lb);
    int  idx = std::stoi(line.substr(lb + 1, rb - lb - 1));
    auto sp  = line.find(' ');
    std::string reg = line.substr(sp + 1, lb - sp - 1);
    return (reg == "q_magic") ? q_count + idx : idx;
}

// Parse the q_stab qubit index from an "if(...) s q_stab[i];" line.
static int parse_if_stab_qubit(const std::string& line) {
    auto p = line.find("q_stab[");
    auto e = line.find(']', p);
    return std::stoi(line.substr(p + 7, e - p - 7));
}

// [magic fork] Parse an operand "q_stab[i]" / "q_magic[j]" into a total-system index.
static int parse_operand(const std::string& op, int q_count) {
    auto lb = op.find('[');
    auto rb = op.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos)
        throw std::runtime_error("MbqcPattern: bad operand '" + op + "'");
    std::string reg = op.substr(0, lb);
    int idx = std::stoi(op.substr(lb + 1, rb - lb - 1));
    if (reg == "q_stab") return idx;
    if (reg == "q_magic") return q_count + idx;
    throw std::runtime_error("MbqcPattern: unsupported register '" + reg + "'");
}

// [magic fork] Parse the gate part of an if-line ("s q_stab[2];", "h q_stab[0];",
// "cx q_stab[0],q_stab[1];") into a correction (cond filled by caller).
static MbqcCorrection parse_correction_gate(const std::string& gate, int q_count) {
    auto sp = gate.find(' ');
    auto semi = gate.find(';', sp);
    if (sp == std::string::npos || semi == std::string::npos)
        throw std::runtime_error("MbqcPattern: bad correction gate '" + gate + "'");
    std::string name = gate.substr(0, sp);
    std::string args = gate.substr(sp + 1, semi - sp - 1);
    MbqcCorrection c{{}, 0, -1, -1};
    if (name == "h" || name == "s") {
        c.op = name[0];
        c.a = parse_operand(args, q_count);
    } else if (name == "rusfail") {         // [M5] capped RUS ladder ran out of rungs
        c.op = 'f';
        c.a = parse_operand(args, q_count);
    } else if (name == "cx") {
        auto comma = args.find(',');
        c.op = 'c';
        c.a = parse_operand(args.substr(0, comma), q_count);
        c.b = parse_operand(args.substr(comma + 1), q_count);
    } else {
        throw std::runtime_error("MbqcPattern: unsupported correction gate '" + gate + "'");
    }
    return c;
}

// ── MbqcPattern::from_msi ────────────────────────────────────────────────────

MbqcPattern MbqcPattern::from_msi(const MsiResult& msi) {
    MbqcPattern pat;
    pat.q_count     = msi.q_count;
    pat.t_count     = msi.t_count;
    pat.nr_mmts     = msi.nr_mmts;
    pat.cx_count    = msi.cx_count;
    pat.hs_count    = msi.hs_count;
    pat.circuit_list = msi.circuit_list;
    pat.tdg_indices  = msi.tdg_indices;
    pat.magic_blocks = msi.magic_blocks;
    pat.rus_mode     = msi.n_rus_qubits > 0;

    // [magic fork] classical-bit ids, assigned in order of first appearance.
    std::map<std::string, int> bit_id;
    auto id_of = [&](const std::string& key) {
        auto it = bit_id.find(key);
        if (it != bit_id.end()) return it->second;
        int id = static_cast<int>(bit_id.size());
        bit_id.emplace(key, id);
        return id;
    };

    const auto& cl  = msi.circuit_list;
    int         q   = msi.q_count;
    int         sz  = static_cast<int>(cl.size());
    pat.last_use.assign(msi.q_count + msi.t_count, -1);
    auto touch = [&](int idx_q, int pos) {
        if (idx_q >= 0 && idx_q < static_cast<int>(pat.last_use.size()) && pos > pat.last_use[idx_q])
            pat.last_use[idx_q] = pos;
    };

    // [M5] "if(...) measure ..." is a conditional measurement, not a correction.
    auto is_cond_measure = [&](const std::string& l) {
        if (!starts_with(l, "if(")) return false;
        size_t gp = 0;
        parse_if_condition(l, &gp);
        return starts_with(l.substr(gp), "measure ");
    };

    // Walk the circuit once.
    for (int i = 0; i < sz; ++i) {
        const std::string* linep = &cl[i];
        std::vector<int> mcond;
        std::string cond_line_body;
        if (is_cond_measure(cl[i])) {
            size_t gp = 0;
            for (const auto& key : parse_if_condition(cl[i], &gp)) mcond.push_back(id_of(key));
            cond_line_body = cl[i].substr(gp);
            linep = &cond_line_body;
        }
        const auto& line = *linep;

        if (starts_with(line, "measure ")) {
            // Count how many if-lines immediately follow (stop at a conditional
            // measurement, which starts a new entry).
            int if_count = 0;
            int if_qubit = -1;
            for (int j = i + 1; j < sz && starts_with(cl[j], "if(") && !is_cond_measure(cl[j]); ++j) {
                if (if_count == 0)
                    if_qubit = parse_if_stab_qubit(cl[j]);
                ++if_count;
            }

            // Gadget measures are immediately preceded by a "cx q_stab[k],q_magic[j];"
            // line.  The if_qubit comes from the if-lines (same stab qubit).
            // Plain output measures have no if-lines.
            int qubit_idx = parse_measure_qubit(line, q);
            touch(qubit_idx, i);
            if (qubit_idx >= q && mcond.empty()) ++pat.uncond_magic_meas;

            MbqcMeasurement m{qubit_idx,
                              /*circuit_pos=*/i,
                              /*if_qubit_idx=*/if_qubit,
                              /*num_if_lines=*/if_count,
                              /*cbit=*/-1, /*corrections=*/{}, /*cond=*/{}};

            // [magic fork] classical target and generic corrections.
            auto arrow = line.find("-> ");
            if (arrow != std::string::npos) {
                auto semi = line.find(';', arrow);
                std::string bit = line.substr(arrow + 3, semi - arrow - 3);
                m.cbit = id_of(bit);
                m.output = starts_with(bit, "c_stab[");            // [item 1]
            }
            for (int j = i + 1; j < i + 1 + if_count; ++j) {
                size_t gate_pos = 0;
                auto keys = parse_if_condition(cl[j], &gate_pos);
                MbqcCorrection c = parse_correction_gate(cl[j].substr(gate_pos), q);
                for (const auto& key : keys) c.cond.push_back(id_of(key));
                touch(c.a, i);
                if (c.b >= 0) touch(c.b, i);
                m.corrections.push_back(std::move(c));
            }
            m.cond = std::move(mcond);
            pat.measurements.push_back(std::move(m));
            i += if_count;

        } else if (starts_with(line, "if")) {
            throw std::runtime_error("MbqcPattern: unattached conditional line: " + line);
        } else if (!line.empty()) {
            // [P2.1] Pre-parse unconditional Clifford gates (same rules as backward_apply_gate).
            if (starts_with(line, "h ")) {
                auto pos = line.find("q_stab[");
                auto end = line.find(']', pos);
                int a = std::stoi(line.substr(pos + 7, end - pos - 7));
                pat.gates.push_back({'h', a, -1, i});
                touch(a, i);
            } else if (starts_with(line, "sdg ")) {
                auto pos = line.find("q_stab[");
                auto end = line.find(']', pos);
                int a = std::stoi(line.substr(pos + 7, end - pos - 7));
                pat.gates.push_back({'d', a, -1, i});
                touch(a, i);
            } else if (starts_with(line, "s ")) {
                auto pos = line.find("q_stab[");
                auto end = line.find(']', pos);
                int a = std::stoi(line.substr(pos + 7, end - pos - 7));
                pat.gates.push_back({'s', a, -1, i});
                touch(a, i);
            } else if (starts_with(line, "cx ")) {
                auto p1 = line.find("q_stab[");
                auto e1 = line.find(']', p1);
                int c = std::stoi(line.substr(p1 + 7, e1 - p1 - 7));
                auto comma = line.find(',', e1);
                auto semi = line.find(';', comma);
                int t = parse_operand(line.substr(comma + 1, semi - comma - 1), q);
                pat.gates.push_back({'c', c, t, i});
                touch(c, i);
                touch(t, i);
            } else if (starts_with(line, "rz(")) {
                auto rp = line.find(") ");
                double ang = std::stod(line.substr(3, rp - 3));
                auto pos = line.find("q_stab[", rp);
                auto end = line.find(']', pos);
                int a = std::stoi(line.substr(pos + 7, end - pos - 7));
                MbqcGate g{'r', a, -1, i, ang, 0.0, 0.0, 0.0};
                pat.gates.push_back(g);
                pat.direct_sim_ops = true;
                touch(a, i);
            } else if (starts_with(line, "reset ")) {
                auto pos = line.find("q_stab[");
                auto end = line.find(']', pos);
                int a = std::stoi(line.substr(pos + 7, end - pos - 7));
                MbqcGate g{'0', a, -1, i, 0.0, 0.0, 0.0, 0.0};
                pat.gates.push_back(g);
                pat.direct_sim_ops = true;
                // Mark the most recent measurement on qubit `a` as retiring before reset.
                for (int mi = static_cast<int>(pat.measurements.size()) - 1; mi >= 0; --mi) {
                    if (pat.measurements[mi].qubit_idx == a) {
                        pat.measurements[mi].retire_on_measure = true;
                        break;
                    }
                }
                touch(a, i);
            } else if (starts_with(line, "pauli_noise(")) {
                auto rp = line.find(") ");
                std::string pstr = line.substr(12, rp - 12);
                auto c1 = pstr.find(',');
                auto c2 = pstr.find(',', c1 + 1);
                double px = std::stod(pstr.substr(0, c1));
                double py = std::stod(pstr.substr(c1 + 1, c2 - c1 - 1));
                double pz = std::stod(pstr.substr(c2 + 1));
                auto pos = line.find("q_stab[", rp);
                auto end = line.find(']', pos);
                int a = std::stoi(line.substr(pos + 7, end - pos - 7));
                MbqcGate g{'n', a, -1, i, 0.0, px, py, pz};
                pat.gates.push_back(g);
                pat.direct_sim_ops = true;
                touch(a, i);
            }
        }
    }

    pat.num_cbits = static_cast<int>(bit_id.size());
    std::vector<bool> cbit_used(static_cast<size_t>(pat.num_cbits), false);
    for (const auto& m : pat.measurements) {
        for (int b : m.cond)
            if (b >= 0 && b < pat.num_cbits) cbit_used[static_cast<size_t>(b)] = true;
        for (const auto& c : m.corrections)
            for (int b : c.cond)
                if (b >= 0 && b < pat.num_cbits) cbit_used[static_cast<size_t>(b)] = true;
    }
    for (auto& m : pat.measurements) {
        m.gates_feedback = !m.corrections.empty() ||
            (m.cbit >= 0 && m.cbit < pat.num_cbits && cbit_used[static_cast<size_t>(m.cbit)]);
    }
    assert(static_cast<int>(pat.measurements.size()) == msi.nr_mmts);
    return pat;
}
