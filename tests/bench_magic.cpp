// bench_magic.cpp — [magic fork, M4] resource counts / histograms for the
// benchmark circuits of circuits/gen/magic_bench.py (MBQC pipeline).
//
//   bench_magic counts <shots> <seed> <file.qasm> ...
//       dummy mode (coin-flip outcomes), greedy off (-1) and on (1); one CSV row per
//       (circuit, greedy):
//       name,qubits,magic,n_t,n_cs,n_ccz,greedy,measured,avg_w,max_w,depth,cx,
//       n_rot,rus_qubits,gadget_meas,rus_fail,meas_hist,meas_ne_gadget,n_rot_input,model_rungs
//       ([M5]; meas_hist = "k:count;...", meas_ne_gadget = shots with #measured != #gadget meas.;
//        [2026-12-02] n_rot = rotations compiled after merging, n_rot_input = in the input,
//        model_rungs = sum over compiled ladders of 2 (1 - 2^-L): expected rungs per shot of a
//        circuit model in which every rung is a fair coin and failures are never corrected)
//   bench_magic hist <shots> <seed> <file.qasm>
//       statevector mode, greedy off; prints "<outcome> <count>" (char j = qubit j);
//       measured Paulis / magic qubits / weights on stderr.
//
// Each circuit is copied to build/bench_work/<name>/ so that the MSI / output files
// never land in circuits/.

#include "../src/pbc_compiler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

static std::string stage(const std::string& path, std::string& name) {
    fs::path p(path);
    name = p.stem().string();
    fs::path dir = fs::path("build/bench_work") / name;
    fs::create_directories(dir);
    fs::copy_file(p, dir / p.filename(), fs::copy_options::overwrite_existing);
    return dir.string() + "/";
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: bench_magic counts|hist <shots> <seed> <file.qasm> ...\n");
        return 2;
    }
    const std::string mode = argv[1];
    const int shots = std::atoi(argv[2]);
    const unsigned seed = static_cast<unsigned>(std::strtoul(argv[3], nullptr, 10));

    if (mode == "hist") {
        std::string name;
        std::string dir = stage(argv[4], name);
        auto r = run_pbc_mbqc(dir, name, "MSI", "Out", "Res", shots, 0, /*dummy=*/false,
                              /*greedy=*/-1, seed, /*threads=*/2);
        for (const auto& [k, v] : r.histogram) std::printf("%s %d\n", k.c_str(), v);
        std::fprintf(stderr, "measured %.4f magic %d avg_w %.4f max_w %d gadget_meas %.4f "
                     "rus_fail %d meas_ne_gadget %d sv_mode %s sv_max_live %d\n", r.num_measured,
                     r.t_count, r.avg_magic_weight, r.max_magic_weight, r.avg_gadget_meas,
                     r.rus_failures, r.shots_meas_ne_gadget, sv_mode_name(r.sv_mode), r.sv_max_live);
        return 0;
    }
    if (mode != "counts") { std::fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 2; }

    std::printf("name,qubits,magic,n_t,n_cs,n_ccz,greedy,measured,avg_w,max_w,depth,cx,"
                "n_rot,rus_qubits,gadget_meas,rus_fail,meas_hist,meas_ne_gadget,n_rot_input,"
                "model_rungs\n");
    for (int i = 4; i < argc; ++i) {
        std::string name;
        std::string dir = stage(argv[i], name);
        for (int g : {-1, 1}) {
            auto r = run_pbc_mbqc(dir, name, "MSI", "Out", "Res", shots, 0, /*dummy=*/true,
                                  g, seed, /*threads=*/2);
            std::string hist;
            for (const auto& [k, v] : r.measured_hist)
                hist += (hist.empty() ? "" : ";") + std::to_string(k) + ":" + std::to_string(v);
            double model = 0;
            for (int L : r.rus_ladder_len) model += 2.0 * (1.0 - std::ldexp(1.0, -L));
            std::printf("%s,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%d,%.2f,%.2f,%d,%d,%.4f,%d,%s,%d,%d,%.6f\n",
                        name.c_str(), r.q_count, r.t_count, r.n_t, r.n_cs, r.n_ccz, g,
                        r.num_measured, r.avg_magic_weight, r.max_magic_weight,
                        r.compiled_depth, r.compiled_cx, r.n_rot, r.n_rus_qubits,
                        r.avg_gadget_meas, r.rus_failures, hist.c_str(),
                        r.shots_meas_ne_gadget, r.n_rot_input, model);
            std::fflush(stdout);
        }
    }
    return 0;
}
