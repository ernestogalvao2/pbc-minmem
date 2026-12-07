// diag_rungs.cpp — [magic fork, 2026-12-02] check of report Proposition 3 on the generic-angle RUS
// benchmarks: rungs per rotation = f + (1-f) * 2(1 - 2^-K), with f = fraction of rotations
// whose first rung anti-commutes (only rung 0 can), and at most q free rotations per shot
// (Proposition 2).  Dummy mode (rung outcomes are exact fair coins), MBQC pipeline, cap K = 20.
// usage: build/diag_rungs [shots]   (run from the fork root; make diag_rungs)
#include "../src/pbc_compiler.h"
#include "../src/mbqc_pattern.h"
#include "../src/qasm_parser.h"
#include <cmath>
#include <cstdio>
#include <string>
static bool sw(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }
static void check(const std::string& dir, const std::string& name, int shots) {
    QuCirc qc(dir, name);
    auto msi = qc.msi_circuit("", "");
    MbqcPattern pat = MbqcPattern::from_msi(msi);
    const int K = 20;
    AcStats agg;
    long long rungs = 0;
    for (int s = 0; s < shots; ++s) {
        PbcStateMbqc st(pat.n());
        st.q_count = pat.q_count; st.t_count = pat.t_count; st.dummy = true;
        st.magic_blocks = pat.magic_blocks; st.tdg_indices = pat.tdg_indices;
        st.cbits.assign(pat.num_cbits, -1); st.rus_mode = pat.rus_mode;
        st.rng.seed(1000 + s); st.ac_stats = &agg;
        auto [P0, o0] = initialize_lists(pat.q_count, pat.t_count);
        st.pipc_Paulis = P0; st.pipc_outcomes = o0; st.all_Paulis = P0; st.all_outcomes = o0;
        int k = 0; const int nm = (int)pat.measurements.size();
        for (int idx = 0; idx < (int)pat.circuit_list.size(); ++idx) {
            const auto& line = pat.circuit_list[idx];
            if (k < nm && pat.measurements[k].circuit_pos == idx) {
                const auto& m = pat.measurements[k++];
                bool run = true;
                for (int b : m.cond) if (st.cbits[b] != 1) { run = false; break; }
                if (run) compiling_mbqc(st, m);
                else if (m.cbit >= 0) st.cbits[m.cbit] = 0;
            } else if (!sw(line, "if") && !line.empty()) st.tab.backward_apply_gate(line, pat.q_count);
        }
        rungs += st.n_gadget_meas - (msi.n_t + 2 * msi.n_cs + 3 * msi.n_ccz);
    }
    const double N = (double)msi.n_rot * shots;
    const double f = agg.n_ac_gm / N;
    const double c = 2 * (1 - std::ldexp(1.0, -K));
    const double pred = f + (1 - f) * c, meas = rungs / N;
    const double sd = std::sqrt((1 - f) * 2.0 / N);          // geometric ladders: variance ~2 each
    std::printf("%-16s q=%d rot=%3d f=%.3f free/shot=%.3f  rungs/rot measured %.4f  predicted %.4f"
                "  diff %+.4f (%+.1f sd)  dep_GM=%d det_GM=%d\n", name.c_str(), msi.q_count, msi.n_rot,
                f, agg.n_ac_gm / (double)shots, meas, pred, meas - pred, (meas - pred) / sd,
                agg.n_dep_gm, agg.n_det_gm);
}

int main(int argc, char** argv) {
    const int shots = argc > 1 ? std::atoi(argv[1]) : 2000;
    for (const char* c : {"tfim_3_1", "tfim_3_2", "tfim_4_2", "tfim_6_2", "tfim_8_4"})
        check("circuits/rus/tfim/", c, shots);
    for (const char* c : {"rot_layers_3_2", "rot_layers_4_3", "rot_layers_6_4"})
        check("circuits/rus/rot_layers/", c, shots);
}
