// examples/custom_backend_demo.cpp — Minimal LiveBackend integration example.
//
// Demonstrates how an HPC / QPU developer subclasses LiveBackend (5 virtuals)
// to couple PBC-MinMem's adaptive controller with a hardware timing model
// (trapped-ion, neutral-atom, superconducting, or fault-tolerant logical QPU).
//
// Build and run from the repository root:
//   make demo-adapter
//   ./build/demo_adapter examples/large/ tfim1d_100_3 --pivot-policy oldest

#include "../src/hw_report.h"
#include "../src/pbc_compiler.h"
#include "../src/profiling_backend.h"
#include "../src/rot_reduce.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

// Minimal custom LiveBackend subclass illustrating the 5-method device hook.
// Replace the forwarding calls below with your QPU / control-FPGA RPCs.
struct MyDevice final : LiveBackend {
    LiveBackend& inner;
    uint64_t n_shots = 0;
    uint64_t n_prep_blocks = 0;
    uint64_t n_reads = 0;

    explicit MyDevice(LiveBackend& b) : inner(b) {}

    int max_live_qubits() const override { return inner.max_live_qubits(); }
    void begin_shot() override {
        ++n_shots;
        inner.begin_shot();
    }
    void prepare(const MagicBlock& block) override {
        ++n_prep_blocks;
        inner.prepare(block);
    }
    int measure_release(const LiveRead& read) override {
        ++n_reads;
        return inner.measure_release(read);
    }
    int choose_pivot(uint64_t live_sup, const int* slot_ages, int width) override {
        return inner.choose_pivot(live_sup, slot_ages, width);
    }
    void end_shot() noexcept override { inner.end_shot(); }
};

struct ScopedTempDir {
    std::filesystem::path path;
    bool active = false;
    std::filesystem::path create() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "pbc_demo_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* made = ::mkdtemp(buf.data());
        if (!made) throw std::runtime_error("failed to create temporary scratch directory");
        path = made;
        active = true;
        return path;
    }
    ~ScopedTempDir() noexcept {
        if (active) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

int parse_pos_int(const char* raw, const char* flag) {
    const size_t len = std::strlen(raw);
    if (len == 0) throw std::invalid_argument(std::string("empty integer for ") + flag);
    int v = 0;
    const auto res = std::from_chars(raw, raw + len, v);
    if (res.ec != std::errc{} || res.ptr != raw + len || v < 1)
        throw std::invalid_argument(std::string(flag) + " must be an integer >= 1 (got '" + raw + "')");
    return v;
}

double parse_nonneg_double(const char* raw, const char* flag) {
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if (!end || *end != '\0' || end == raw || !std::isfinite(v) || v < 0.0)
        throw std::invalid_argument(std::string(flag) + " must be a finite number >= 0 (got '" + raw + "')");
    return v;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc < 3) {
            std::cerr << "Usage: " << argv[0]
                      << " <dir> <circuit> [--shots N] [--ctrl-step-us F]"
                      << " [--pivot-policy newest|oldest|deadline|weighted|lookahead|hw-aware]"
                      << " [--two-sided|--reorder]\n";
            return 1;
        }
        std::string dir = argv[1];
        if (!dir.empty() && dir.back() != '/') dir += '/';
        std::string circuit = argv[2];
        int shots = 10;
        int group_mode = 4; // default --reorder
        PivotPolicy pol = PivotPolicy::Oldest;
        bool ctrl_step_set = false;
        double ctrl_step_us = 0.0;

        for (int i = 3; i < argc; ++i) {
            const char* arg = argv[i];
            if (std::strcmp(arg, "--shots") == 0) {
                if (i + 1 >= argc) throw std::invalid_argument("--shots requires a value");
                shots = parse_pos_int(argv[++i], "--shots");
            } else if (std::strcmp(arg, "--ctrl-step-us") == 0) {
                if (i + 1 >= argc) throw std::invalid_argument("--ctrl-step-us requires a value");
                ctrl_step_us = parse_nonneg_double(argv[++i], "--ctrl-step-us");
                ctrl_step_set = true;
            } else if (std::strcmp(arg, "--pivot-policy") == 0) {
                if (i + 1 >= argc) throw std::invalid_argument("--pivot-policy requires a value");
                pol = parse_pivot_policy(argv[++i]);
            } else if (std::strcmp(arg, "--two-sided") == 0) {
                group_mode = 3;
            } else if (std::strcmp(arg, "--reorder") == 0) {
                group_mode = 4;
            } else {
                throw std::invalid_argument(std::string("unknown option: ") + arg);
            }
        }

        // Stage circuit into an auto-cleaned scratch directory so intermediates never pollute `dir`.
        std::string qasm_name = circuit;
        if (qasm_name.size() < 5 || qasm_name.substr(qasm_name.size() - 5) != ".qasm")
            qasm_name += ".qasm";
        const std::filesystem::path src_path = std::filesystem::path(dir) / qasm_name;
        if (!std::filesystem::exists(src_path))
            throw std::runtime_error("cannot open circuit file: " + src_path.string());

        ScopedTempDir scratch;
        const std::filesystem::path work_dir = scratch.create();
        std::filesystem::copy_file(src_path, work_dir / qasm_name);
        const std::string work_str = work_dir.string() + "/";

        QuCirc::group_mode_default() = group_mode;
        pivot_policy_default() = pol;

        // 1. Compile circuit once offline (no qubits allocated yet).
        QuCirc qc(work_str, circuit);
        const MsiResult msi = qc.msi_circuit(work_str, "MSI_demo", false);

        // 2. Single-pass custom LiveBackend + controller latency + 5-platform hardware scorecard.
        NullBackend null_dev;
        MyDevice my_dev(null_dev);
        ProfilingBackend prof(my_dev, "my-device");
        HwReportBackend hwr(prof);
        run_pbc_mbqc_prebuilt(work_str, circuit, "MSI_demo", "Demo_out", "Demo_res",
                              shots, 0, false, -1, 7, 1, false, 20,
                              SvMode::Compressed, &msi, &hwr);

        std::cout << "Circuit: " << src_path.string()
                  << "  (pivot=" << pivot_policy_name(pol)
                  << ", shots=" << shots << ")\n"
                  << "MyDevice calls: shots=" << my_dev.n_shots
                  << ", prepare_blocks=" << my_dev.n_prep_blocks
                  << ", measure_release=" << my_dev.n_reads << "\n"
                  << "Peak live magic qubits: " << prof.peak_live()
                  << "  |  Prepared/shot: " << (prof.prepared_qubits() / std::max<uint64_t>(1, prof.sessions()))
                  << "  |  Reads/shot: " << (prof.read_release() / std::max<uint64_t>(1, prof.sessions()))
                  << " (explicit conditional-Clifford reads: " << (prof.feedback_reads() / std::max<uint64_t>(1, prof.sessions())) << ")\n"
                  << "Qubit lifetime (steps): mean=" << std::fixed << std::setprecision(2)
                  << prof.mean_qubit_lifetime_steps()
                  << ", max=" << prof.max_qubit_lifetime_steps() << "\n";
        prof.report_line(std::cout);

        // Unified single-clock scorecard (default_hardware_profiles; logical T_L = 10 s for d=17).
        const double applied_ctrl = ctrl_step_set
            ? ctrl_step_us
            : (prof.inter_step_count() > 0 ? prof.inter_step_p50_us() : 0.0);
        const char* ctrl_src = ctrl_step_set
            ? "user"
            : (prof.inter_step_count() > 0 ? "measured_p50" : "none");
        hwr.print_table(std::cout, applied_ctrl, ctrl_src);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
