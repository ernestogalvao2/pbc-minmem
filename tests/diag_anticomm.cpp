// diag_anticomm.cpp — Idea 7 preliminary diagnostic (see pbc_ideas.tex §7).
// [OPT FORK] Part of PBC_cpp_opt.
//
// Hypothesis: if a measurement Pauli anti-commutes (AC) with some PIPC Pauli,
// the V-gate correction changes the tableau; this might (in principle) make
// the *next* Pauli dependent on the PIPC — which would reduce r below t.
// r̄ = t empirically on all structured benchmarks, but we've never looked at
// whether individual AC-followed-by-dep events happen at all during shots.
//
// This diagnostic runs several circuit families over many shots and counts:
//   • n_ac, n_dep, n_det, n_ind per shot (classification of each magic mmt)
//   • n_after_ac_{ac,dep,det,ind} — the branch taken by the measurement that
//     IMMEDIATELY FOLLOWS an AC event.  A nonzero n_after_ac_dep/det would
//     be evidence that Idea 7 has a viable mechanism.
//
// Output: one row per circuit with per-shot averages and totals.

#include "../src/pbc_compiler.h"
#include "../src/mbqc_pattern.h"
#include "../src/qasm_parser.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// [magic fork, 2026-12-02] inside the repository (was /tmp/pbc_diag_anticomm/)
static const std::string DIAG_DIR = "build/diag_anticomm_tmp/";

// ── helpers ──────────────────────────────────────────────────────────────────

static bool sw(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

static void emit_toffoli(std::ostringstream& qasm, int a, int b, int c) {
    qasm << "h q[" << c << "];\n";
    qasm << "cx q[" << b << "],q[" << c << "];\n";
    qasm << "tdg q[" << c << "];\n";
    qasm << "cx q[" << a << "],q[" << c << "];\n";
    qasm << "t q[" << c << "];\n";
    qasm << "cx q[" << b << "],q[" << c << "];\n";
    qasm << "tdg q[" << c << "];\n";
    qasm << "cx q[" << a << "],q[" << c << "];\n";
    qasm << "t q[" << b << "];\n";
    qasm << "t q[" << c << "];\n";
    qasm << "h q[" << c << "];\n";
    qasm << "cx q[" << a << "],q[" << b << "];\n";
    qasm << "t q[" << a << "];\n";
    qasm << "tdg q[" << b << "];\n";
    qasm << "cx q[" << a << "],q[" << b << "];\n";
}

// ── circuit generators ───────────────────────────────────────────────────────

static void gen_toffoli_cascade(const std::string& dir, const std::string& name,
                                 int n_tof) {
    int n_qubits = 2 + n_tof;
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    for (int i = 0; i < 2; ++i) qasm << "h q[" << i << "];\n";
    for (int i = 0; i < n_tof; ++i) {
        int ctrl1, ctrl2, target = 2 + i;
        if (i == 0) { ctrl1 = 0; ctrl2 = 1; }
        else { ctrl1 = 2 + i - 1; ctrl2 = (i % 2 == 1) ? 0 : 1; }
        emit_toffoli(qasm, ctrl1, ctrl2, target);
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

static void gen_t_layer_cake(const std::string& dir, const std::string& name,
                              int n_qubits, int n_layers) {
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
    for (int layer = 0; layer < n_layers; ++layer) {
        for (int i = 0; i < n_qubits - 1; ++i)
            qasm << "cx q[" << i << "],q[" << i + 1 << "];\n";
        for (int i = 0; i < n_qubits; ++i) qasm << "t q[" << i << "];\n";
        if (layer < n_layers - 1) {
            for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
        }
    }
    for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

static void gen_hidden_shift(const std::string& dir, const std::string& name,
                              int n_qubits, uint64_t shift_bits) {
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
    for (int i = 0; i < n_qubits; ++i) {
        if ((shift_bits >> i) & 1) qasm << "t q[" << i << "];\n";
    }
    for (int i = 0; i < n_qubits - 1; ++i) {
        if (((shift_bits >> i) & 1) && ((shift_bits >> (i + 1)) & 1)) {
            qasm << "h q[" << i + 1 << "];\n";
            qasm << "cx q[" << i << "],q[" << i + 1 << "];\n";
            qasm << "h q[" << i + 1 << "];\n";
        }
    }
    for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

static void gen_mcx_ladder(const std::string& dir, const std::string& name,
                            int n_controls) {
    int n_anc = (n_controls >= 3) ? n_controls - 2 : 0;
    int n_qubits = n_controls + 1 + n_anc;
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    int target = n_controls;
    for (int i = 0; i < n_controls; ++i) qasm << "h q[" << i << "];\n";
    if (n_controls == 2) {
        emit_toffoli(qasm, 0, 1, target);
    } else {
        int anc_base = n_controls + 1;
        emit_toffoli(qasm, 0, 1, anc_base);
        for (int i = 2; i < n_controls - 1; ++i)
            emit_toffoli(qasm, anc_base + i - 2, i, anc_base + i - 1);
        emit_toffoli(qasm, anc_base + n_controls - 3, n_controls - 1, target);
        for (int i = n_controls - 2; i >= 2; --i)
            emit_toffoli(qasm, anc_base + i - 2, i, anc_base + i - 1);
        emit_toffoli(qasm, 0, 1, anc_base);
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

// Adversarial: dense random Clifford prefix + T layer + dense random
// Clifford middle + T layer + dense random Clifford suffix.  The goal
// is to produce entangling Cliffords that mix magic-qubit indices so
// AC events become likely.
static void gen_adversarial(const std::string& dir, const std::string& name,
                             int n_qubits, int n_t_layers, int cliff_per_layer,
                             std::mt19937& rng) {
    std::uniform_int_distribution<int> qdist(0, n_qubits - 1);
    std::uniform_int_distribution<int> gdist(0, 2);  // 0=H 1=S 2=CX
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    for (int i = 0; i < n_qubits; ++i) qasm << "h q[" << i << "];\n";
    for (int lay = 0; lay < n_t_layers; ++lay) {
        for (int g = 0; g < cliff_per_layer; ++g) {
            int pick = gdist(rng);
            if (pick == 2 && n_qubits >= 2) {
                int c = qdist(rng), t = qdist(rng);
                while (t == c) t = qdist(rng);
                qasm << "cx q[" << c << "],q[" << t << "];\n";
            } else if (pick == 0) {
                qasm << "h q[" << qdist(rng) << "];\n";
            } else {
                qasm << "s q[" << qdist(rng) << "];\n";
            }
        }
        for (int i = 0; i < n_qubits; ++i) qasm << "t q[" << i << "];\n";
    }
    for (int g = 0; g < cliff_per_layer; ++g) {
        int pick = gdist(rng);
        if (pick == 2 && n_qubits >= 2) {
            int c = qdist(rng), t = qdist(rng);
            while (t == c) t = qdist(rng);
            qasm << "cx q[" << c << "],q[" << t << "];\n";
        } else if (pick == 0) {
            qasm << "h q[" << qdist(rng) << "];\n";
        } else {
            qasm << "s q[" << qdist(rng) << "];\n";
        }
    }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
}

static int gen_random(const std::string& dir, const std::string& name,
                      int n_qubits, int n_gates, double t_prob, double cx_prob,
                      std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int>     qdist(0, n_qubits - 1);
    std::ostringstream qasm;
    qasm << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
    qasm << "qreg q[" << n_qubits << "];\ncreg c[" << n_qubits << "];\n";
    int t_count = 0;
    for (int g = 0; g < n_gates; ++g) {
        if (n_qubits >= 2 && unit(rng) < cx_prob) {
            int c = qdist(rng), t = qdist(rng);
            while (t == c) t = qdist(rng);
            qasm << "cx q[" << c << "],q[" << t << "];\n";
        } else {
            int q = qdist(rng);
            double r = unit(rng);
            if (r < t_prob) {
                if (unit(rng) < 0.5) qasm << "t q[" << q << "];\n";
                else                 qasm << "tdg q[" << q << "];\n";
                ++t_count;
            } else if (r < t_prob + (1.0 - t_prob) / 2.0) {
                qasm << "h q[" << q << "];\n";
            } else {
                qasm << "s q[" << q << "];\n";
            }
        }
    }
    if (t_count == 0) { qasm << "h q[0];\nt q[0];\nh q[0];\n"; t_count = 1; }
    for (int q = 0; q < n_qubits; ++q)
        qasm << "measure q[" << q << "] -> c[" << q << "];\n";
    std::filesystem::create_directories(dir);
    std::ofstream out(dir + name + ".qasm");
    out << qasm.str();
    return t_count;
}

// ── shot runner that mirrors run_one_shot_mbqc ───────────────────────────────

static void run_one_shot_ac(const MbqcPattern& pattern,
                            int greedy_order,
                            unsigned seed,
                            AcStats& stats) {
    int q_count = pattern.q_count;
    int t_count = pattern.t_count;
    int n       = pattern.n();

    PbcStateMbqc state(n);
    state.q_count      = q_count;
    state.t_count      = t_count;
    state.dummy        = true;
    state.greedy_order = greedy_order;
    state.tdg_indices  = pattern.tdg_indices;
    state.rng.seed(seed);
    state.ac_stats     = &stats;

    auto [init_Paulis, init_outcomes] = initialize_lists(q_count, t_count);
    state.pipc_Paulis   = init_Paulis;
    state.pipc_outcomes = init_outcomes;
    state.reduced_pipc_cache.clear();
    state.all_Paulis    = init_Paulis;
    state.all_outcomes  = init_outcomes;

    int meas_k = 0;
    for (const auto& line : pattern.circuit_list) {
        if (sw(line, "measure ")) {
            compiling_mbqc(state, pattern.measurements[meas_k++]);
        } else if (!sw(line, "if") && !line.empty()) {
            state.tab.backward_apply_gate(line, q_count);
        }
    }
}

// ── run a circuit ────────────────────────────────────────────────────────────

struct DiagRow {
    std::string family;
    std::string name;
    int q;
    int t;
    int shots;
    AcStats agg;
};

static DiagRow run_circuit(const std::string& family, const std::string& name,
                           int shots, unsigned seed_base) {
    QuCirc qc(DIAG_DIR, name);
    auto msi = qc.msi_circuit("", "");
    MbqcPattern pattern = MbqcPattern::from_msi(msi);

    AcStats agg;
    for (int s = 0; s < shots; ++s) {
        AcStats local;
        run_one_shot_ac(pattern, /*greedy_order=*/1, seed_base + s, local);
        agg.n_total         += local.n_total;
        agg.n_ac            += local.n_ac;
        agg.n_dependent     += local.n_dependent;
        agg.n_deterministic += local.n_deterministic;
        agg.n_independent   += local.n_independent;
        agg.n_ac_gm += local.n_ac_gm; agg.n_ac_cm += local.n_ac_cm;
        agg.n_ind_gm += local.n_ind_gm; agg.n_ind_cm += local.n_ind_cm;
        agg.n_dep_gm += local.n_dep_gm; agg.n_dep_cm += local.n_dep_cm;
        agg.n_det_gm += local.n_det_gm; agg.n_det_cm += local.n_det_cm;
        agg.n_after_ac_total += local.n_after_ac_total;
        agg.n_after_ac_ac   += local.n_after_ac_ac;
        agg.n_after_ac_dep  += local.n_after_ac_dep;
        agg.n_after_ac_det  += local.n_after_ac_det;
        agg.n_after_ac_ind  += local.n_after_ac_ind;
        agg.n_ac_gm_next_gm_dep += local.n_ac_gm_next_gm_dep;
        agg.n_ac_gm_next_gm_det += local.n_ac_gm_next_gm_det;
    }
    return {family, name, pattern.q_count, pattern.t_count, shots, agg};
}

static void print_header() {
    std::cout << std::left
              << std::setw(8)  << "family"
              << std::setw(22) << "name"
              << std::setw(4)  << "q"
              << std::setw(5)  << "t"
              << std::right
              << std::setw(8) << "ac_GM"
              << std::setw(8) << "ac_CM"
              << std::setw(8) << "ind_GM"
              << std::setw(8) << "ind_CM"
              << std::setw(8) << "dep_GM"
              << std::setw(8) << "dep_CM"
              << std::setw(8) << "det_GM"
              << std::setw(8) << "det_CM"
              << std::setw(11) << "acGM>GMdp"
              << std::setw(11) << "acGM>GMdt"
              << "\n";
}

static void print_row(const DiagRow& r) {
    std::cout << std::left
              << std::setw(8)  << r.family
              << std::setw(22) << r.name.substr(0, 21)
              << std::setw(4)  << r.q
              << std::setw(5)  << r.t
              << std::right
              << std::setw(8) << r.agg.n_ac_gm
              << std::setw(8) << r.agg.n_ac_cm
              << std::setw(8) << r.agg.n_ind_gm
              << std::setw(8) << r.agg.n_ind_cm
              << std::setw(8) << r.agg.n_dep_gm
              << std::setw(8) << r.agg.n_dep_cm
              << std::setw(8) << r.agg.n_det_gm
              << std::setw(8) << r.agg.n_det_cm
              << std::setw(11) << r.agg.n_ac_gm_next_gm_dep
              << std::setw(11) << r.agg.n_ac_gm_next_gm_det
              << "\n";
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "\n===============================================================\n"
              << " diag_anticomm — Idea 7 preliminary investigation\n"
              << " Per-shot anti-commuting event classification (greedy order 1)\n"
              << "===============================================================\n\n"
              << " GM = gadget (magic) measurement, CM = output (comp-basis) mmt.\n"
              << " ac/ind/dep/det = branch taken in compiling_mbqc.\n"
              << " Idea 7 reduces r below t  ⇔  acGM>GMdp + acGM>GMdt > 0,\n"
              << "   i.e. an AC on a GM causes the next GM to become dep/det.\n\n";

    std::filesystem::create_directories(DIAG_DIR);
    std::mt19937 rng(12345);
    const int SHOTS = 512;

    std::vector<DiagRow> rows;

    // ── Structured ────────────────────────────────────────────────────────
    std::cout << "--- Structured circuits ---\n";
    print_header();

    for (int n_tof : {3, 5, 7, 9}) {
        std::string name = "tof_" + std::to_string(n_tof);
        gen_toffoli_cascade(DIAG_DIR, name, n_tof);
        auto r = run_circuit("toff", name, SHOTS, rng());
        print_row(r);
        rows.push_back(r);
    }
    for (auto [nq, nl] : std::vector<std::pair<int,int>>{{4,3},{5,3},{6,3}}) {
        std::string name = "tlayer_" + std::to_string(nq) + "q_" + std::to_string(nl);
        gen_t_layer_cake(DIAG_DIR, name, nq, nl);
        auto r = run_circuit("tlayer", name, SHOTS, rng());
        print_row(r);
        rows.push_back(r);
    }
    for (int nq : {6, 8, 10}) {
        uint64_t shift = (1ULL << nq) - 1;  // all-ones, maximal T count
        std::string name = "hs_" + std::to_string(nq);
        gen_hidden_shift(DIAG_DIR, name, nq, shift);
        auto r = run_circuit("hshift", name, SHOTS, rng());
        print_row(r);
        rows.push_back(r);
    }
    for (int nc : {3, 5, 7}) {
        std::string name = "mcx_" + std::to_string(nc);
        gen_mcx_ladder(DIAG_DIR, name, nc);
        auto r = run_circuit("mcx", name, SHOTS, rng());
        print_row(r);
        rows.push_back(r);
    }

    // ── Random T-heavy ─────────────────────────────────────────────────────
    std::cout << "\n--- Random T-heavy circuits (t_prob=0.25, cx_prob=0.25) ---\n";
    print_header();
    for (int trial = 0; trial < 6; ++trial) {
        int nq = 3 + trial % 3;  // 3..5
        int ng = 25 + 10 * (trial % 3);
        std::string name = "rand_" + std::to_string(nq) + "q_" + std::to_string(ng) + "g_" + std::to_string(trial);
        gen_random(DIAG_DIR, name, nq, ng, 0.25, 0.25, rng);
        auto r = run_circuit("random", name, SHOTS, rng());
        print_row(r);
        rows.push_back(r);
    }

    // ── Adversarial: dense random Clifford + T-layers ──────────────────────
    std::cout << "\n--- Adversarial: random-Clifford-between-T-layers ---\n";
    print_header();
    for (int trial = 0; trial < 6; ++trial) {
        int nq = 3 + trial % 3;  // 3..5
        int nl = 3 + trial % 2;  // 3..4 T layers
        int cpl = 4 * nq;        // dense Clifford per layer
        std::string name = "adv_" + std::to_string(nq) + "q_" + std::to_string(nl) + "L_" + std::to_string(trial);
        gen_adversarial(DIAG_DIR, name, nq, nl, cpl, rng);
        auto r = run_circuit("adv", name, SHOTS, rng());
        print_row(r);
        rows.push_back(r);
    }

    // ── Summary ────────────────────────────────────────────────────────────
    long long tot_ac_gm = 0, tot_ac_cm = 0, tot_ind_gm = 0,
              tot_ac_gm_gm_dep = 0, tot_ac_gm_gm_det = 0,
              tot_dep_any_after_ac = 0, tot_det_any_after_ac = 0,
              sum_t = 0, sum_ind_all = 0;
    for (const auto& r : rows) {
        tot_ac_gm += r.agg.n_ac_gm;
        tot_ac_cm += r.agg.n_ac_cm;
        tot_ind_gm += r.agg.n_ind_gm;
        tot_ac_gm_gm_dep += r.agg.n_ac_gm_next_gm_dep;
        tot_ac_gm_gm_det += r.agg.n_ac_gm_next_gm_det;
        tot_dep_any_after_ac += r.agg.n_after_ac_dep;
        tot_det_any_after_ac += r.agg.n_after_ac_det;
        sum_t += static_cast<long long>(r.t) * r.shots;
        sum_ind_all += r.agg.n_ind_gm + r.agg.n_ind_cm;
    }

    std::cout << "\n===============================================================\n"
              << "SUMMARY across " << rows.size() << " circuits\n"
              << "===============================================================\n"
              << "  AC events on GMs (gadget)   : " << tot_ac_gm << "\n"
              << "  AC events on CMs (output)   : " << tot_ac_cm << "\n"
              // [magic fork, 2026-12-02] The quantity r (quantum measurements per shot) is
              // independent GMs + independent CMs.  The original summary used ind_GM only and
              // concluded that AC-on-GM saves magic states (r/t ~ 0.70); in fact the quantum
              // measurement moves to an output measurement (report, Proposition 1: r = t when
              // every qubit is measured, as in all circuits here).
              << "  independent GMs (gadget)    : " << tot_ind_gm << "\n"
              << "  independent GMs + CMs (= r) : " << sum_ind_all << "\n"
              << "  sum of t over shots         : " << sum_t << "\n"
              << "    → r = t in every shot?  "
              << (sum_ind_all == sum_t ? "YES" : "NO") << "  (r <= t per shot)\n\n"
              << "  dep following AC (any type) : " << tot_dep_any_after_ac << "\n"
              << "  det following AC (any type) : " << tot_det_any_after_ac << "\n"
              << "  AC_GM → next GM dep         : " << tot_ac_gm_gm_dep << "  (CRITICAL)\n"
              << "  AC_GM → next GM det         : " << tot_ac_gm_gm_det << "  (CRITICAL)\n\n";

    if (tot_ac_gm_gm_dep + tot_ac_gm_gm_det > 0) {
        std::cout << "  Idea 7 MECHANISM OBSERVED: AC on a GM made the next\n"
                  << "  GM dep/det — this would reduce r below t.\n";
    } else if (tot_ac_gm == 0) {
        std::cout << "  No AC events ever happen on gadget measurements in\n"
                  << "  these circuits — Idea 7 has no foothold.  All AC\n"
                  << "  events are on output measurements (CMs), which don't\n"
                  << "  consume magic states anyway.\n";
    } else {
        std::cout << "  AC-on-GM events occur, but the following GM never\n"
                  << "  becomes dep/det.  r=t still holds structurally in all\n"
                  << "  tested circuits.\n";
    }
    std::cout << "\n";
    return 0;
}
