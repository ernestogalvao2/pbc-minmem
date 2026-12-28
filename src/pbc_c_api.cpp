#include "pbc_c_api.h"

#include "circuit_prepass.h"
#include "hw_profile.h"
#include "hw_report.h"
#include "hybrid_cap.h"
#include "noisy_backend.h"
#include "pbc_compiler.h"
#include "profiling_backend.h"
#include "qasm_parser.h"
#include "readout_only_m1.h"
#include "reference_backend.h"
#include "rot_reduce.h"
#include "routed_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

struct PbcCompiledCircuit {
    MsiResult msi;
    CompileConfig compile_cfg;
    double compile_ms = 0.0;
};

namespace {

char* dup_cstr(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(static_cast<char>(c)); break;
        }
    }
    return out;
}

struct ScopedScratchDir {
    std::filesystem::path path;
    bool active = false;
    std::filesystem::path create() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "pbc_capi_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* made = ::mkdtemp(buf.data());
        if (!made) throw std::runtime_error("failed to create temporary directory via mkdtemp");
        path = made;
        active = true;
        return path;
    }
    ~ScopedScratchDir() noexcept {
        if (active) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

PivotPolicy decode_c_pivot_policy(int p) {
    switch (p) {
        case 0: return PivotPolicy::Newest;
        case 1: return PivotPolicy::Oldest;
        case 2: return PivotPolicy::Deadline;
        case 3: return PivotPolicy::Weighted;
        case 4: return PivotPolicy::Lookahead;
        case 5: return PivotPolicy::HwAware;
        default: throw std::invalid_argument("pivot_policy must be in 0..5");
    }
}

BatchReadoutMode decode_c_batch_readout(int b) {
    switch (b) {
        case 0: return BatchReadoutMode::Off;
        case 1: return BatchReadoutMode::Strict;
        case 2: return BatchReadoutMode::Dag;
        default: throw std::invalid_argument("batch_readout must be in 0..2");
    }
}

PrepassMode decode_c_prepass_mode(int m, int group_mode) {
    if (m < 0) return (group_mode >= 2) ? PrepassMode::Auto : PrepassMode::Off;
    switch (m) {
        case 0: return PrepassMode::Off;
        case 1: return PrepassMode::Auto;
        case 2: return PrepassMode::Ssa;
        case 3: return PrepassMode::Resynth;
        case 4: return PrepassMode::Full;
        default: throw std::invalid_argument("prepass_mode must be in -1..4");
    }
}

ReorderOpt decode_c_reorder_opt(int o) {
    switch (o) {
        case 0: return ReorderOpt::Width;
        case 1: return ReorderOpt::Area;
        case 2: return ReorderOpt::MaxAge;
        case 3: return ReorderOpt::Cx;
        case 4: return ReorderOpt::FeedbackDepth;
        default: throw std::invalid_argument("reorder_opt must be in 0..4");
    }
}

unsigned resolve_effective_seed(unsigned seed) {
    if (seed != 0) return seed;
    std::random_device rd;
    unsigned s = rd();
    return s == 0 ? 1u : s;
}

int32_t encode_gadget_kind(GadgetKind k) {
    switch (k) {
        case GadgetKind::T:    return 0;
        case GadgetKind::Tdg:  return 1;
        case GadgetKind::CS:   return 2;
        case GadgetKind::CSdg: return 3;
        case GadgetKind::CCZ:  return 4;
        case GadgetKind::Rot:  return 5;
    }
    return 0;
}

class CallbackLiveBackend final : public LiveBackend {
    PbcLiveBackendCallbacks cb_;
    int max_live_;

public:
    explicit CallbackLiveBackend(const PbcLiveBackendCallbacks& cb) : cb_(cb) {
        if (cb_.struct_size != sizeof(PbcLiveBackendCallbacks))
            throw std::invalid_argument("PbcLiveBackendCallbacks::struct_size mismatch (initialize via pbc_default_live_backend_callbacks)");
        if (!cb_.begin_shot || !cb_.prepare || !cb_.measure_release || !cb_.end_shot)
            throw std::invalid_argument("PbcLiveBackendCallbacks requires non-NULL begin_shot, prepare, measure_release, and end_shot");
        int lim = (cb_.max_live_qubits <= 0) ? 26 : cb_.max_live_qubits;
        max_live_ = std::max(1, std::min(63, lim));
    }

    int max_live_qubits() const override { return max_live_; }

    void begin_shot() override { cb_.begin_shot(cb_.user_data); }

    void prepare(const MagicBlock& block) override {
        PbcMagicBlock b{};
        b.kind = encode_gadget_kind(block.kind);
        b.first = block.first;
        b.size = block.size;
        b.angle = block.angle;
        cb_.prepare(cb_.user_data, &b);
    }

    int measure_release(const LiveRead& read) override {
        PbcLiveRead r{};
        r.width = read.width;
        r.pivot = read.pivot;
        r.h = read.h;
        r.sh = read.sh;
        r.controls = read.controls;
        r.uniform = read.uniform;
        r.reverse_draw = read.reverse_draw ? 1 : 0;
        r.gates_feedback = read.gates_feedback ? 1 : 0;
        r.causal_depth = read.causal_depth;
        int out = cb_.measure_release(cb_.user_data, &r);
        if (out != 0 && out != 1)
            throw std::runtime_error("PbcLiveBackendCallbacks::measure_release must return 0 or 1");
        return out;
    }

    int choose_pivot(uint64_t live_sup, const int* slot_ages, int width) override {
        if (!cb_.choose_pivot) return -1;
        return cb_.choose_pivot(cb_.user_data, live_sup, slot_ages, width);
    }

    void end_shot() noexcept override { cb_.end_shot(cb_.user_data); }
};

void validate_task1_options(const PbcTask1Options& o, bool require_shots) {
    if (o.struct_size != sizeof(PbcTask1Options))
        throw std::invalid_argument("PbcTask1Options::struct_size mismatch (initialize via pbc_default_task1_options)");
    if (require_shots && o.shots < 1) throw std::invalid_argument("shots must be at least 1");
    if (o.threads < 1) throw std::invalid_argument("threads must be at least 1");
    if (o.group_mode < 0 || o.group_mode > 4)
        throw std::invalid_argument("group_mode must be in 0..4");
    if (o.complete_readouts < 0 || o.complete_readouts > 3)
        throw std::invalid_argument("complete_readouts must be in 0..3");
    if (o.rus_cap < 1 || o.rus_cap > 52)
        throw std::invalid_argument("rus_cap must be in 1..52");
    if (o.reorder_exact_k < 0 || o.reorder_exact_k > 20)
        throw std::invalid_argument("reorder_exact_k must be in 0..20");
    if (o.group_rank_cap < 1 || o.group_rank_cap > 63)
        throw std::invalid_argument("group_rank_cap must be in 1..63");
    if (o.target_width < -1)
        throw std::invalid_argument("target_width must be >= -1");
    (void)decode_c_pivot_policy(o.pivot_policy);
    (void)decode_c_prepass_mode(o.prepass_mode, o.group_mode);
    (void)decode_c_reorder_opt(o.reorder_opt);
    if ((o.reference_backend ? 1 : 0) + (o.null_backend ? 1 : 0) + (o.noisy_backend ? 1 : 0) > 1)
        throw std::invalid_argument("choose at most one of reference_backend, null_backend, and noisy_backend");
    if (o.noisy_backend && o.dummy)
        throw std::invalid_argument("noisy_backend cannot be combined with dummy");
    if (o.ctrl_step_us != 0.0 && (!std::isfinite(o.ctrl_step_us) || o.ctrl_step_us < 0.0))
        throw std::invalid_argument("ctrl_step_us must be finite and >= 0");
    const bool has_profile_or_arch = (o.target_arch && o.target_arch[0] != '\0') ||
                                     (o.hw_profile_path && o.hw_profile_path[0] != '\0');
    const bool wants_any_backend = (o.reference_backend != 0) || (o.null_backend != 0) ||
                                   (o.noisy_backend != 0) || (o.profile_latency != 0) ||
                                   (o.hw_report != 0) || has_profile_or_arch;
    if (o.readout_only_m1 && (wants_any_backend || o.dummy || o.sim_direct_rz || o.sv_fp32))
        throw std::invalid_argument(
            "readout_only_m1 cannot be combined with live/profiling/noisy/routed backends, dummy, sim_direct_rz, or sv_fp32");
    if (o.sim_direct_rz && (!o.use_mbqc || wants_any_backend))
        throw std::invalid_argument("sim_direct_rz requires default MBQC CPU execution without live/profiling/noisy/routed backends");
    if (o.sv_fp32 && (!o.use_mbqc || wants_any_backend))
        throw std::invalid_argument("sv_fp32 requires default MBQC compressed CPU execution without live/profiling/noisy/routed backends");
}

CompileConfig make_compile_config(const PbcTask1Options& o, bool force_schedule) {
    CompileConfig c;
    c.group_mode = o.group_mode;
    c.prepass_mode = decode_c_prepass_mode(o.prepass_mode, o.group_mode);
    c.free_gadgets = false;
    c.rus_cap = o.rus_cap;
    c.skip_t_opt = false;
    c.sim_direct_rz = (o.sim_direct_rz != 0);
    c.capture_schedule = force_schedule || (o.capture_schedule != 0);
    c.rot.complete_readouts = o.complete_readouts;
    c.rot.min_area = (o.min_area != 0);
    c.rot.target_width = o.target_width;
    c.rot.reorder_opt = decode_c_reorder_opt(o.reorder_opt);
    c.rot.group_rank_cap = o.group_rank_cap;
    c.rot.reorder_exact_k = o.reorder_exact_k;
    c.rot.no_t_merge = false;
    c.rot.iter_free_merge = 1;
    return c;
}

bool load_optional_device_profile(const char* target_arch,
                                  const char* hw_profile_path,
                                  hw::DeviceProfile& out_prof) {
    const std::string arch = target_arch ? std::string(target_arch) : std::string();
    const std::string path = hw_profile_path ? std::string(hw_profile_path) : std::string();
    if (arch.empty() && path.empty()) return false;
    out_prof = !path.empty() ? hw::load_device_profile_json(path)
                             : hw::preset_device_profile(arch);
    if (!path.empty() && !arch.empty() && !out_prof.arch_preset.empty() &&
        hw::detail_hw::to_lower(out_prof.arch_preset) != hw::detail_hw::to_lower(arch)) {
        throw std::invalid_argument("hw_profile_path arch_preset conflicts with target_arch");
    }
    return true;
}

char* run_task1_internal(const MsiResult& pre_msi,
                         double pre_msi_time_s,
                         const PbcTask1Options& o,
                         const PbcLiveBackendCallbacks* cb_backend,
                         const char* raw_qasm_for_ro) {
    const PivotPolicy pp = decode_c_pivot_policy(o.pivot_policy);
    const unsigned eff_seed = resolve_effective_seed(o.seed);

    if (cb_backend && (o.reference_backend || o.null_backend || o.noisy_backend))
        throw std::invalid_argument("custom callback backend cannot be combined with reference_backend, null_backend, or noisy_backend");
    if (o.readout_only_m1 && cb_backend)
        throw std::invalid_argument("readout_only_m1 cannot be combined with a custom callback backend");
    if ((o.sim_direct_rz || o.sv_fp32) && cb_backend)
        throw std::invalid_argument("sim_direct_rz and sv_fp32 cannot be combined with a custom callback backend");
    if (o.readout_only_m1 && !raw_qasm_for_ro)
        throw std::invalid_argument("readout_only_m1 is not supported on pre-compiled handles; pass raw QASM to pbc_run_task1_qasm_json");

    // Opt-in Task 1 readout-only m=1 shortcut when raw QASM is available (all backend conflicts rejected above).
    if (o.readout_only_m1 && raw_qasm_for_ro) {
        QuCirc qc_ro = QuCirc::from_text(raw_qasm_for_ro);
        ReadoutOnlyM1Options ro_opts;
        auto ro_res = compile_readout_only_m1_qasm(qc_ro, ro_opts);
        if (ro_res.eligible && ro_res.uses_custom_sampler()) {
            const auto rs = sample_readout_only_m1(ro_res, o.shots, eff_seed, ro_opts);
            std::ostringstream js;
            js << std::fixed << std::setprecision(6)
               << "{\"schema\":1,\"version\":\"" << pbc_version() << "\",\"task\":\"task1\""
               << ",\"pipeline\":\"readout_only_m1\""
               << ",\"synthetic\":false,\"result_kind\":\"physical\",\"dummy\":false"
               << ",\"shots\":" << o.shots
               << ",\"seed\":" << eff_seed
               << ",\"threads\":1"
               << ",\"group_mode\":" << o.group_mode
               << ",\"complete_readouts\":" << o.complete_readouts
               << ",\"q_count\":" << ro_res.prog.n
               << ",\"t_count\":" << ro_res.prog.magic_out
               << ",\"live_probe\":" << rs.live_probe
               << ",\"sv_max_live\":" << rs.sv_max_live
               << ",\"offline_compile_ms\":" << std::setprecision(3) << ro_res.compile_ms
               << ",\"shots_wall_s\":" << std::setprecision(6) << rs.wall_s
               << ",\"readout_only_m1\":{\"eligible\":true,\"method\":\"" << json_escape(ro_res.method) << "\""
               << ",\"w_sim\":" << ro_res.w_sim << ",\"w_ret\":" << ro_res.w_ret;
            if (ro_res.has_exact_exp_o) {
                js << ",\"exact_exp_o\":" << std::setprecision(17) << ro_res.exact_exp_o
                   << ",\"exact_prob1\":" << std::setprecision(17) << ro_res.exact_prob1;
            }
            js << "},\"histogram\":{";
            bool first_h = true;
            if (rs.count0 > 0) { js << "\"0\":" << rs.count0; first_h = false; }
            if (rs.count1 > 0) { if (!first_h) js << ","; js << "\"1\":" << rs.count1; }
            js << "}}";
            return dup_cstr(js.str());
        }
    }

    hw::DeviceProfile dev_profile;
    const bool want_routed = load_optional_device_profile(o.target_arch, o.hw_profile_path, dev_profile);
    const bool want_hw = (o.hw_report != 0);
    const bool use_null = (o.null_backend != 0);
    const bool want_noisy = (o.noisy_backend != 0);
    const bool want_prof = (o.profile_latency != 0) || want_hw;
    const bool want_backend = (cb_backend != nullptr) || (o.reference_backend != 0) ||
                              use_null || want_noisy || want_routed || want_prof;
    const bool use_mbqc = (o.use_mbqc != 0) || want_backend;
    if (want_backend && (o.threads != 1 || o.dummy))
        throw std::invalid_argument("live/profiling/noisy/routed backends require threads == 1 and dummy == 0");

    ReferenceBackend ref_dev;
    NullBackend null_dev;
    std::unique_ptr<CallbackLiveBackend> cb_dev;
    std::unique_ptr<NoisyLiveBackend> noisy_dev;
    std::unique_ptr<RoutedLiveBackend> routed_dev;
    std::unique_ptr<ProfilingBackend> prof_dev;
    std::unique_ptr<HwReportBackend> hw_dev;
    LiveBackend* active = nullptr;
    if (want_backend) {
        LiveBackend* base_ptr = nullptr;
        std::string label = "cpu-reference";
        if (cb_backend) {
            cb_dev = std::make_unique<CallbackLiveBackend>(*cb_backend);
            base_ptr = cb_dev.get();
            label = "c-callback";
        } else if (use_null) {
            base_ptr = &null_dev;
            label = "null-controller";
        } else if (want_noisy) {
            NoiseConfig nc = want_routed
                ? NoiseConfig::from_device_profile(dev_profile, eff_seed)
                : NoiseConfig::helios(eff_seed);
            if (o.p1_depol >= 0.0) nc.eps_1q = o.p1_depol;
            if (o.p2_depol >= 0.0) nc.eps_2q = o.p2_depol;
            if (o.p_meas >= 0.0)   nc.eps_ro = o.p_meas;
            noisy_dev = std::make_unique<NoisyLiveBackend>(nc);
            base_ptr = noisy_dev.get();
            label = "noisy-reference";
        } else {
            base_ptr = &ref_dev;
        }
        if (want_routed) {
            routed_dev = std::make_unique<RoutedLiveBackend>(*base_ptr, dev_profile);
            base_ptr = routed_dev.get();
        }
        if (want_prof) {
            prof_dev = std::make_unique<ProfilingBackend>(*base_ptr, label);
            if (want_hw) {
                hw_dev = std::make_unique<HwReportBackend>(*prof_dev);
                active = hw_dev.get();
            } else {
                active = prof_dev.get();
            }
        } else {
            active = base_ptr;
        }
    }

    ExecConfig exec_cfg;
    exec_cfg.pivot_policy = pp;
    exec_cfg.batch_readout = decode_c_batch_readout(o.batch_readout);
    exec_cfg.batch_width_cap = (o.target_width > 0) ? o.target_width : 0;
    exec_cfg.sv_fp32 = (o.sv_fp32 != 0);

    PbcResult result = use_mbqc
        ? run_pbc_mbqc_prebuilt("", "input", "", "", "",
                                o.shots, 0, o.dummy != 0, -1, eff_seed, o.threads,
                                false, o.rus_cap, SvMode::Compressed, &pre_msi, active, &exec_cfg)
        : run_pbc_prebuilt("", "input", "", "", "",
                           o.shots, 0, o.dummy != 0, -1, eff_seed, o.threads,
                           false, o.rus_cap, SvMode::Compressed, &pre_msi);

    const double offline_compile_ms = (pre_msi_time_s + result.compile_time_s) * 1e3;
    if (prof_dev) prof_dev->set_offline_compile_ms(offline_compile_ms);

    const double rus_p_bound = rus_per_shot_failure_bound(result.n_rot, o.rus_cap);
    const bool is_synth = use_null || (o.dummy != 0);
    const char* backend_name = cb_backend ? "c-callback"
                                          : (want_noisy ? "noisy"
                                                        : (use_null ? "null"
                                                                    : (o.reference_backend ? "reference"
                                                                                           : (o.dummy ? "dummy" : "cpu"))));
    const char* res_kind = use_null ? "synthetic_profile"
                                    : (o.dummy ? "synthetic_dummy"
                                               : (want_noisy ? "noisy" : "physical"));
    std::ostringstream js;
    js << std::fixed << std::setprecision(6)
       << "{\"schema\":1,\"version\":\"" << pbc_version() << "\",\"task\":\"task1\""
       << ",\"pipeline\":\"" << (use_mbqc ? "mbqc" : "string") << "\""
       << ",\"backend\":\"" << backend_name << "\""
       << ",\"synthetic\":" << (is_synth ? "true" : "false")
       << ",\"result_kind\":\"" << res_kind << "\""
       << ",\"dummy\":" << (o.dummy ? "true" : "false")
       << ",\"sim_direct_rz\":" << (o.sim_direct_rz ? "true" : "false")
       << ",\"sv_fp32\":" << (o.sv_fp32 ? "true" : "false")
       << ",\"shots\":" << o.shots
       << ",\"seed\":" << eff_seed
       << ",\"threads\":" << o.threads
       << ",\"group_mode\":" << o.group_mode
       << ",\"complete_readouts\":" << o.complete_readouts
       << ",\"min_area\":" << (o.min_area ? "true" : "false")
       << ",\"pivot_policy\":\"" << pivot_policy_name(pp) << "\""
       << ",\"batch_readout\":\"" << batch_readout_name(exec_cfg.batch_readout) << "\""
       << ",\"q_count\":" << result.q_count
       << ",\"t_count\":" << result.t_count
       << ",\"n_t\":" << result.n_t
       << ",\"n_cs\":" << result.n_cs
       << ",\"n_ccz\":" << result.n_ccz
       << ",\"n_rot\":" << result.n_rot
       << ",\"rus_cap\":" << o.rus_cap
       << ",\"rus_failures\":" << result.rus_failures
       << ",\"rus_failed_shots\":" << result.rus_failed_shots
       << ",\"rus_failure_prob_bound\":" << std::scientific << std::setprecision(6) << rus_p_bound << std::fixed
       << ",\"rus_exact_ok\":" << (result.rus_failures == 0 ? "true" : "false")
       << ",\"live_probe\":" << result.live_probe
       << ",\"sv_max_live\":" << result.sv_max_live
       << ",\"compiled_depth\":" << result.compiled_depth
       << ",\"compiled_hs\":" << result.compiled_hs
       << ",\"compiled_cx\":" << result.compiled_cx
       << ",\"num_measured\":" << result.num_measured
       << ",\"offline_compile_ms\":" << std::setprecision(3) << offline_compile_ms
       << ",\"shots_wall_s\":" << std::setprecision(6) << result.total_time_s;
    if (o.group_mode) {
        const auto& g = pre_msi.group;
        js << ",\"group_pass\":{\"magic_in\":" << g.magic_in
           << ",\"magic_out\":" << g.magic_out
           << ",\"n_early\":" << g.n_early
           << ",\"n_completed\":" << g.n_completed
           << ",\"cut_before\":" << g.cut_before
           << ",\"cut_after\":" << g.cut_after
           << ",\"area_before\":" << g.area_before
           << ",\"area_after\":" << g.area_after
           << ",\"exact_dp_used\":" << (g.exact_dp_used ? "true" : "false") << "}";
    }
    if (o.capture_schedule && pre_msi.has_schedule) {
        std::string sj = compiled_schedule_to_json(pre_msi.schedule);
        while (!sj.empty() && (sj.back() == '\n' || sj.back() == '\r')) sj.pop_back();
        js << ",\"schedule\":" << sj;
    }
    if (!use_null) {
        js << ",\"histogram\":{";
        bool first = true;
        for (const auto& [k, v] : result.histogram) {
            if (!first) js << ",";
            first = false;
            js << "\"" << json_escape(k) << "\":" << v;
        }
        js << "}";
    }
    if (prof_dev) {
        js << ",\"latency_profile\":";
        prof_dev->write_json(js);
    }
    if (hw_dev) {
        const bool override_ctrl = (o.ctrl_step_us > 0.0);
        const bool has_p50 = (prof_dev && prof_dev->inter_step_count() > 0);
        const double ctrl_val = override_ctrl ? o.ctrl_step_us : (has_p50 ? prof_dev->inter_step_p50_us() : 0.0);
        const char* ctrl_src = override_ctrl ? "override" : (has_p50 ? "measured_p50" : "none");
        js << ",\"hw_report\":";
        hw_dev->write_json(js, ctrl_val, ctrl_src);
    }
    if (noisy_dev) {
        js << ",\"noisy_report\":";
        noisy_dev->write_json(js);
    }
    js << "}";
    return dup_cstr(js.str());
}

}  // namespace

extern "C" {

const char* pbc_version(void) {
    return "1.0.0";
}

uint32_t pbc_abi_version(void) {
    return PBC_C_API_ABI_VERSION;
}

PbcTask1Options pbc_default_task1_options(void) {
    PbcTask1Options o{};
    o.struct_size = static_cast<uint32_t>(sizeof(PbcTask1Options));
    o.shots = 1024;
    o.group_mode = 4;
    o.complete_readouts = 0;
    o.min_area = 0;
    o.pivot_policy = 0;
    o.seed = 0;
    o.threads = 1;
    o.rus_cap = 20;
    o.dummy = 0;
    o.use_mbqc = 1;
    o.reference_backend = 0;
    o.null_backend = 0;
    o.profile_latency = 0;
    o.hw_report = 0;
    o.prepass_mode = -1;
    o.reorder_opt = 0;
    o.target_width = -1;
    o.reorder_exact_k = 0;
    o.group_rank_cap = 63;
    o.readout_only_m1 = 0;
    o.sim_direct_rz = 0;
    o.sv_fp32 = 0;
    o.capture_schedule = 0;
    o.ctrl_step_us = 0.0;
    o.noisy_backend = 0;
    o.p1_depol = -1.0;
    o.p2_depol = -1.0;
    o.p_meas = -1.0;
    o.target_arch = nullptr;
    o.hw_profile_path = nullptr;
    o.batch_readout = 0;
    return o;
}

PbcTask2CapOptions pbc_default_task2_cap_options(void) {
    PbcTask2CapOptions o{};
    o.struct_size = static_cast<uint32_t>(sizeof(PbcTask2CapOptions));
    o.cap = 2;
    o.adaptive = 1;
    o.use_bennett = 0;
    o.opt_sampling = 1;
    o.lower_physical_blocks = 1;
    o.partial_reduce_blocks = 1;
    o.pivot_policy = 0;
    o.precision = 0.05;
    o.confidence = 0.99;
    o.seed = 0;
    o.threads = 1;
    o.rus_cap = 20;
    o.reference_backend = 0;
    o.null_backend = 0;
    o.profile_latency = 0;
    o.hw_report = 0;
    o.readout_only_m1 = 0;
    o.ro_force_sample = 0;
    o.max_v = 16;
    o.max_leaves = 4096;
    o.ctrl_step_us = 0.0;
    o.target_arch = nullptr;
    o.hw_profile_path = nullptr;
    return o;
}

PbcLiveBackendCallbacks pbc_default_live_backend_callbacks(void) {
    PbcLiveBackendCallbacks cb{};
    cb.struct_size = static_cast<uint32_t>(sizeof(PbcLiveBackendCallbacks));
    cb.max_live_qubits = 26;
    cb.user_data = nullptr;
    cb.begin_shot = nullptr;
    cb.prepare = nullptr;
    cb.measure_release = nullptr;
    cb.choose_pivot = nullptr;
    cb.end_shot = nullptr;
    return cb;
}

PbcCompiledCircuit* pbc_compile_qasm(const char* qasm_text,
                                     const PbcTask1Options* opts_in,
                                     char** err_out) {
    if (err_out) *err_out = nullptr;
    try {
        if (!qasm_text) throw std::invalid_argument("qasm_text must not be NULL");
        PbcTask1Options o = opts_in ? *opts_in : pbc_default_task1_options();
        validate_task1_options(o, /*require_shots=*/false);
        CompileConfig ccfg = make_compile_config(o, /*force_schedule=*/true);

        const auto t0 = std::chrono::steady_clock::now();
        QuCirc qc = QuCirc::from_text(qasm_text);
        qc.set_compile_config(ccfg);
        MsiResult msi = qc.msi_circuit("", "", false);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        auto handle = std::make_unique<PbcCompiledCircuit>();
        handle->msi = std::move(msi);
        handle->compile_cfg = ccfg;
        handle->compile_ms = ms;
        return handle.release();
    } catch (const std::exception& e) {
        if (err_out) *err_out = dup_cstr(e.what());
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = dup_cstr("unknown C++ exception in pbc_compile_qasm");
        return nullptr;
    }
}

char* pbc_compiled_schedule_json(const PbcCompiledCircuit* compiled,
                                 char** err_out) {
    if (err_out) *err_out = nullptr;
    try {
        if (!compiled) throw std::invalid_argument("compiled handle must not be NULL");
        if (!compiled->msi.has_schedule)
            throw std::runtime_error("compiled circuit does not contain a schedule");
        return dup_cstr(compiled_schedule_to_json(compiled->msi.schedule));
    } catch (const std::exception& e) {
        if (err_out) *err_out = dup_cstr(e.what());
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = dup_cstr("unknown C++ exception in pbc_compiled_schedule_json");
        return nullptr;
    }
}

char* pbc_run_compiled_task1_json(const PbcCompiledCircuit* compiled,
                                  const PbcTask1Options* run_opts_in,
                                  const PbcLiveBackendCallbacks* backend,
                                  char** err_out) {
    if (err_out) *err_out = nullptr;
    try {
        if (!compiled) throw std::invalid_argument("compiled handle must not be NULL");
        PbcTask1Options o = run_opts_in ? *run_opts_in : pbc_default_task1_options();
        validate_task1_options(o, /*require_shots=*/true);
        // Reflect the compiled circuit's compile-time modes in the JSON report.
        o.group_mode = compiled->compile_cfg.group_mode;
        o.complete_readouts = compiled->compile_cfg.rot.complete_readouts;
        o.min_area = compiled->compile_cfg.rot.min_area ? 1 : 0;
        o.rus_cap = compiled->compile_cfg.rus_cap;
        return run_task1_internal(compiled->msi, 0.0, o, backend, nullptr);
    } catch (const std::exception& e) {
        if (err_out) *err_out = dup_cstr(e.what());
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = dup_cstr("unknown C++ exception in pbc_run_compiled_task1_json");
        return nullptr;
    }
}

void pbc_free_compiled(PbcCompiledCircuit* compiled) {
    delete compiled;
}

char* pbc_run_task1_with_backend_json(const char* qasm_text,
                                      const PbcTask1Options* opts_in,
                                      const PbcLiveBackendCallbacks* backend,
                                      char** err_out) {
    if (err_out) *err_out = nullptr;
    try {
        if (!qasm_text) throw std::invalid_argument("qasm_text must not be NULL");
        PbcTask1Options o = opts_in ? *opts_in : pbc_default_task1_options();
        validate_task1_options(o, /*require_shots=*/true);

        CompileConfig ccfg = make_compile_config(o, /*force_schedule=*/false);
        const auto t0 = std::chrono::steady_clock::now();
        QuCirc qc = QuCirc::from_text(qasm_text);
        qc.set_compile_config(ccfg);
        MsiResult pre_msi = qc.msi_circuit("", "", false);
        const double pre_msi_time_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();

        return run_task1_internal(pre_msi, pre_msi_time_s, o, backend, qasm_text);
    } catch (const std::exception& e) {
        if (err_out) *err_out = dup_cstr(e.what());
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = dup_cstr("unknown C++ exception in pbc_run_task1_with_backend_json");
        return nullptr;
    }
}

char* pbc_run_task1_qasm_json(const char* qasm_text,
                              const PbcTask1Options* opts_in,
                              char** err_out) {
    return pbc_run_task1_with_backend_json(qasm_text, opts_in, nullptr, err_out);
}

char* pbc_run_task2_cap_with_backend_json(const char* qasm_text,
                                          const PbcTask2CapOptions* opts_in,
                                          const PbcLiveBackendCallbacks* cb_backend,
                                          char** err_out) {
    if (err_out) *err_out = nullptr;
    try {
        if (!qasm_text) throw std::invalid_argument("qasm_text must not be NULL");
        PbcTask2CapOptions o = opts_in ? *opts_in : pbc_default_task2_cap_options();
        if (o.struct_size != sizeof(PbcTask2CapOptions))
            throw std::invalid_argument("PbcTask2CapOptions::struct_size mismatch (initialize via pbc_default_task2_cap_options)");
        if (o.cap < 0) throw std::invalid_argument("cap must be nonnegative");
        if (o.threads < 1) throw std::invalid_argument("threads must be at least 1");
        if (o.rus_cap < 1 || o.rus_cap > 52)
            throw std::invalid_argument("rus_cap must be in 1..52");
        if (!std::isfinite(o.precision) || o.precision <= 0.0 || o.precision >= 1.0)
            throw std::invalid_argument("precision must be in (0, 1)");
        if (!std::isfinite(o.confidence) || o.confidence <= 0.0 || o.confidence >= 1.0)
            throw std::invalid_argument("confidence must be in (0, 1)");
        if (o.max_v < 1 || o.max_v > 48)
            throw std::invalid_argument("max_v must be in 1..48");
        if (o.max_leaves < 1 || o.max_leaves > 262144)
            throw std::invalid_argument("max_leaves must be in 1..262144");
        if (o.ctrl_step_us != 0.0 && (!std::isfinite(o.ctrl_step_us) || o.ctrl_step_us < 0.0))
            throw std::invalid_argument("ctrl_step_us must be finite and >= 0");
        const PivotPolicy pp = decode_c_pivot_policy(o.pivot_policy);
        if (o.reference_backend && o.null_backend)
            throw std::invalid_argument("choose at most one of reference_backend and null_backend");
        if (cb_backend && (o.reference_backend || o.null_backend))
            throw std::invalid_argument("custom callback backend cannot be combined with reference_backend or null_backend");
        const unsigned eff_seed = resolve_effective_seed(o.seed);

        hw::DeviceProfile dev_profile;
        const bool want_routed = load_optional_device_profile(o.target_arch, o.hw_profile_path, dev_profile);
        const bool want_hw = (o.hw_report != 0);
        const bool use_null = (o.null_backend != 0);
        const bool want_prof = (o.profile_latency != 0) || want_hw;
        const bool want_backend = (cb_backend != nullptr) || (o.reference_backend != 0) ||
                                  use_null || want_routed || want_prof;
        if (want_backend && o.threads != 1)
            throw std::invalid_argument("live/profiling/routed backends require threads == 1");

        ScopedScratchDir wd;
        const std::filesystem::path dir_p = wd.create();
        const std::string dir = dir_p.string() + "/";
        const std::string name = "input";
        {
            std::ofstream f(dir + name + ".qasm");
            if (!f) throw std::runtime_error("failed to stage temporary QASM file");
            f << qasm_text;
        }

        ReferenceBackend ref_dev;
        NullBackend null_dev;
        std::unique_ptr<CallbackLiveBackend> cb_dev;
        std::unique_ptr<RoutedLiveBackend> routed_dev;
        std::unique_ptr<ProfilingBackend> prof_dev;
        std::unique_ptr<HwReportBackend> hw_dev;
        LiveBackend* active = nullptr;
        if (want_backend) {
            LiveBackend* base_ptr = nullptr;
            std::string label = "cpu-reference";
            if (cb_backend) {
                cb_dev = std::make_unique<CallbackLiveBackend>(*cb_backend);
                base_ptr = cb_dev.get();
                label = "c-callback";
            } else if (use_null) {
                base_ptr = &null_dev;
                label = "null-controller";
            } else {
                base_ptr = &ref_dev;
            }
            if (want_routed) {
                routed_dev = std::make_unique<RoutedLiveBackend>(*base_ptr, dev_profile);
                base_ptr = routed_dev.get();
            }
            if (want_prof) {
                prof_dev = std::make_unique<ProfilingBackend>(*base_ptr, label);
                if (want_hw) {
                    hw_dev = std::make_unique<HwReportBackend>(*prof_dev);
                    active = hw_dev.get();
                } else {
                    active = prof_dev.get();
                }
            } else {
                active = base_ptr;
            }
        }

        cap::CapOptions co;
        co.cap = o.cap;
        co.backend = active;
        co.use_exec_cfg = true;
        co.exec_cfg.pivot_policy = pp;
        co.adaptive = (o.adaptive != 0);
        co.use_bennett = (o.use_bennett != 0);
        co.opt_sampling = (o.opt_sampling != 0);
        co.lower_physical_blocks = (o.lower_physical_blocks != 0);
        co.partial_reduce_blocks = (o.partial_reduce_blocks != 0);
        co.precision = o.precision;
        co.confidence = o.confidence;
        co.seed = eff_seed;
        co.num_threads = o.threads;
        co.rus_cap = o.rus_cap;
        co.max_v = o.max_v;
        co.max_leaves = o.max_leaves;
        co.readout_only_m1 = (o.readout_only_m1 != 0);
        co.ro_force_sample = (o.ro_force_sample != 0);

        const cap::CapResult r = cap::hybrid_cap(dir, name, co);
        if (prof_dev) prof_dev->set_offline_compile_ms(r.plan_time_s * 1e3);

        std::ostringstream js;
        js << std::fixed << std::setprecision(6)
           << "{\"schema\":1,\"version\":\"" << pbc_version() << "\",\"task\":\"task2_cap\""
           << ",\"synthetic\":" << (use_null ? "true" : "false")
           << ",\"result_kind\":\"" << (use_null ? "synthetic_profile" : "physical") << "\""
           << ",\"cap\":" << o.cap
           << ",\"adaptive_requested\":" << (o.adaptive ? "true" : "false")
           << ",\"used_adaptive\":" << (r.used_adaptive ? "true" : "false")
           << ",\"opt_sampling\":" << (o.opt_sampling ? "true" : "false")
           << ",\"requested_precision\":" << o.precision
           << ",\"requested_confidence\":" << o.confidence;
        if (!use_null && r.rus_guarantee_valid) {
            js << ",\"precision\":" << o.precision
               << ",\"confidence\":" << o.confidence;
        }
        js << ",\"seed\":" << eff_seed
           << ",\"threads\":" << o.threads
           << ",\"pivot_policy\":\"" << pivot_policy_name(pp) << "\""
           << ",\"t_in\":" << r.t_in
           << ",\"t_opt\":" << r.t_opt
           << ",\"t_red\":" << r.t_red
           << ",\"reg_base\":" << r.reg_base
           << ",\"worst_reg\":" << r.worst_reg
           << ",\"live_max\":" << r.live_max
           << ",\"n_over_cap\":" << r.n_over_cap
           << ",\"n_compiled\":" << r.n_compiled
           << ",\"samples\":" << r.nr_samples
           << ",\"static_samples_ref\":" << r.static_samples_ref
           << ",\"static_samples_ref_status\":\"" << json_escape(r.static_samples_ref_status) << "\""
           << ",\"static_samples_ref_max_v\":" << r.static_samples_ref_max_v
           << ",\"execution_method\":\"" << (r.ro_exact_mean ? "exact_fourier" : "sampled") << "\""
           << ",\"l1_norm\":" << r.l1_norm
           << ",\"rus_cap\":" << r.rus_cap_used
           << ",\"rus_max_ladders\":" << r.rus_max_ladders
           << ",\"rus_failures\":" << r.rus_failures
           << ",\"rus_failed_shots\":" << r.rus_failed_shots
           << ",\"rus_sys_error_bound\":" << std::scientific << r.rus_sys_error_bound << std::fixed
           << ",\"rus_stat_precision\":" << r.rus_stat_precision
           << ",\"rus_guarantee_valid\":" << (r.rus_guarantee_valid ? "true" : "false");
        if (o.readout_only_m1) {
            js << ",\"readout_only_m1\":{\"used\":" << (r.ro_used ? "true" : "false")
               << ",\"eligible\":" << (r.ro_eligible ? "true" : "false")
               << ",\"method\":\"" << json_escape(r.ro_method) << "\""
               << ",\"exact_mean\":" << (r.ro_exact_mean ? "true" : "false") << "}";
        }
        if (!use_null) {
            js << ",\"probability\":" << r.probability
               << ",\"expectation_z\":" << (1.0 - 2.0 * r.probability);
        }
        js << ",\"offline_plan_ms\":" << std::setprecision(3) << (r.plan_time_s * 1e3)
           << ",\"total_wall_s\":" << std::setprecision(6) << r.total_time_s;
        if (prof_dev) {
            js << ",\"latency_profile\":";
            prof_dev->write_json(js);
        }
        if (hw_dev) {
            const bool override_ctrl = (o.ctrl_step_us > 0.0);
            const bool has_p50 = (prof_dev && prof_dev->inter_step_count() > 0);
            const double ctrl_val = override_ctrl ? o.ctrl_step_us : (has_p50 ? prof_dev->inter_step_p50_us() : 0.0);
            const char* ctrl_src = override_ctrl ? "override" : (has_p50 ? "measured_p50" : "none");
            js << ",\"hw_report\":";
            hw_dev->write_json(js, ctrl_val, ctrl_src);
        }
        js << "}";
        return dup_cstr(js.str());
    } catch (const std::exception& e) {
        if (err_out) *err_out = dup_cstr(e.what());
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = dup_cstr("unknown C++ exception in pbc_run_task2_cap_with_backend_json");
        return nullptr;
    }
}

char* pbc_run_task2_cap_qasm_json(const char* qasm_text,
                                  const PbcTask2CapOptions* opts_in,
                                  char** err_out) {
    return pbc_run_task2_cap_with_backend_json(qasm_text, opts_in, nullptr, err_out);
}

void pbc_free_string(char* s) {
    std::free(s);
}

}  // extern "C"
