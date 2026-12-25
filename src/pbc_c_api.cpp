#include "pbc_c_api.h"

#include "circuit_prepass.h"
#include "hw_report.h"
#include "hybrid_cap.h"
#include "pbc_compiler.h"
#include "profiling_backend.h"
#include "qasm_parser.h"
#include "reference_backend.h"
#include "rot_reduce.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

std::mutex g_c_api_mutex;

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

struct GlobalStateGuard {
    int group_mode;
    PrepassMode prepass_mode;
    bool free_gadgets;
    int complete_readouts;
    bool min_area;
    PivotPolicy pivot_policy;
    int target_width;
    ReorderOpt reorder_opt;
    int group_rank_cap_val;
    GlobalStateGuard()
        : group_mode(QuCirc::group_mode_default()),
          prepass_mode(prepass_mode_default()),
          free_gadgets(QuCirc::free_gadgets_default()),
          complete_readouts(complete_readouts_mode()),
          min_area(min_area_mode()),
          pivot_policy(pivot_policy_default()),
          target_width(target_width_budget()),
          reorder_opt(reorder_opt_mode()),
          group_rank_cap_val(group_rank_cap()) {}
    ~GlobalStateGuard() noexcept {
        QuCirc::group_mode_default() = group_mode;
        prepass_mode_default() = prepass_mode;
        QuCirc::free_gadgets_default() = free_gadgets;
        complete_readouts_mode() = complete_readouts;
        min_area_mode() = min_area;
        pivot_policy_default() = pivot_policy;
        target_width_budget() = target_width;
        reorder_opt_mode() = reorder_opt;
        group_rank_cap() = group_rank_cap_val;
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

unsigned resolve_effective_seed(unsigned seed) {
    if (seed != 0) return seed;
    std::random_device rd;
    unsigned s = rd();
    return s == 0 ? 1u : s;
}

}  // namespace

extern "C" {

const char* pbc_version(void) {
    return "1.1.0";
}

PbcTask1Options pbc_default_task1_options(void) {
    PbcTask1Options o{};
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
    return o;
}

PbcTask2CapOptions pbc_default_task2_cap_options(void) {
    PbcTask2CapOptions o{};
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
    return o;
}

char* pbc_run_task1_qasm_json(const char* qasm_text,
                              const PbcTask1Options* opts_in,
                              char** err_out) {
    if (err_out) *err_out = nullptr;
    try {
        if (!qasm_text) throw std::invalid_argument("qasm_text must not be NULL");
        PbcTask1Options o = opts_in ? *opts_in : pbc_default_task1_options();
        if (o.shots < 1) throw std::invalid_argument("shots must be at least 1");
        if (o.threads < 1) throw std::invalid_argument("threads must be at least 1");
        if (o.group_mode < 0 || o.group_mode > 4)
            throw std::invalid_argument("group_mode must be in 0..4");
        if (o.complete_readouts < 0 || o.complete_readouts > 3)
            throw std::invalid_argument("complete_readouts must be in 0..3");
        if (o.rus_cap < 1 || o.rus_cap > 52)
            throw std::invalid_argument("rus_cap must be in 1..52");
        const PivotPolicy pp = decode_c_pivot_policy(o.pivot_policy);
        if (o.reference_backend && o.null_backend)
            throw std::invalid_argument("choose at most one of reference_backend and null_backend");
        const unsigned eff_seed = resolve_effective_seed(o.seed);

        std::lock_guard<std::mutex> api_lock(g_c_api_mutex);

        const bool want_hw = (o.hw_report != 0);
        const bool use_null = (o.null_backend != 0);
        const bool want_prof = (o.profile_latency != 0) || want_hw;
        const bool want_backend = (o.reference_backend != 0) || use_null || want_prof;
        const bool use_mbqc = (o.use_mbqc != 0) || want_backend;
        if (want_backend && (o.threads != 1 || o.dummy))
            throw std::invalid_argument("live/profiling backends require threads == 1 and dummy == 0");

        ScopedScratchDir wd;
        const std::filesystem::path dir_p = wd.create();
        const std::string dir = dir_p.string() + "/";
        const std::string name = "input";
        {
            std::ofstream f(dir + name + ".qasm");
            if (!f) throw std::runtime_error("failed to stage temporary QASM file");
            f << qasm_text;
        }

        GlobalStateGuard guard;
        QuCirc::free_gadgets_default() = false;
        QuCirc::group_mode_default() = o.group_mode;
        prepass_mode_default() = (o.group_mode >= 2) ? PrepassMode::Auto : PrepassMode::Off;
        complete_readouts_mode() = o.complete_readouts;
        min_area_mode() = (o.min_area != 0);
        pivot_policy_default() = pp;
        target_width_budget() = -1;
        reorder_opt_mode() = ReorderOpt::Width;
        group_rank_cap() = 63;

        ReferenceBackend ref_dev;
        NullBackend null_dev;
        std::unique_ptr<ProfilingBackend> prof_dev;
        std::unique_ptr<HwReportBackend> hw_dev;
        LiveBackend* active = nullptr;
        if (want_backend) {
            LiveBackend& base = use_null ? static_cast<LiveBackend&>(null_dev)
                                         : static_cast<LiveBackend&>(ref_dev);
            if (want_prof) {
                prof_dev = std::make_unique<ProfilingBackend>(
                    base, use_null ? "null-controller" : "cpu-reference");
                if (want_hw) {
                    hw_dev = std::make_unique<HwReportBackend>(*prof_dev);
                    active = hw_dev.get();
                } else {
                    active = prof_dev.get();
                }
            } else {
                active = &base;
            }
        }

        MsiResult pre_msi;
        const MsiResult* prebuilt = nullptr;
        double pre_msi_time_s = 0.0;
        if (o.group_mode > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            QuCirc qc(dir, name);
            qc.set_group_mode(o.group_mode);
            qc.set_complete_readouts(o.complete_readouts);
            qc.set_rus_cap(o.rus_cap);
            pre_msi = qc.msi_circuit(dir, "MSI", false);
            pre_msi_time_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            prebuilt = &pre_msi;
        }

        PbcResult result = use_mbqc
            ? run_pbc_mbqc_prebuilt(dir, name, "MSI", "Compilation_data", "Resources_data",
                                    o.shots, 0, o.dummy != 0, -1, eff_seed, o.threads,
                                    false, o.rus_cap, SvMode::Compressed, prebuilt, active)
            : run_pbc_prebuilt(dir, name, "MSI", "Compilation_data", "Resources_data",
                               o.shots, 0, o.dummy != 0, -1, eff_seed, o.threads,
                               false, o.rus_cap, SvMode::Compressed, prebuilt);

        const double offline_compile_ms = (pre_msi_time_s + result.compile_time_s) * 1e3;
        if (prof_dev) prof_dev->set_offline_compile_ms(offline_compile_ms);

        const double rus_p_bound = rus_per_shot_failure_bound(result.n_rot, o.rus_cap);
        const bool is_synth = use_null || (o.dummy != 0);
        std::ostringstream js;
        js << std::fixed << std::setprecision(6)
           << "{\"schema\":1,\"version\":\"" << pbc_version() << "\",\"task\":\"task1\""
           << ",\"pipeline\":\"" << (use_mbqc ? "mbqc" : "string") << "\""
           << ",\"synthetic\":" << (is_synth ? "true" : "false")
           << ",\"result_kind\":\"" << (use_null ? "synthetic_profile" : (o.dummy ? "synthetic_dummy" : "physical")) << "\""
           << ",\"dummy\":" << (o.dummy ? "true" : "false")
           << ",\"shots\":" << o.shots
           << ",\"seed\":" << eff_seed
           << ",\"threads\":" << o.threads
           << ",\"group_mode\":" << o.group_mode
           << ",\"complete_readouts\":" << o.complete_readouts
           << ",\"min_area\":" << (o.min_area ? "true" : "false")
           << ",\"pivot_policy\":\"" << pivot_policy_name(pp) << "\""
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
        if (prebuilt && o.group_mode) {
            const auto& g = prebuilt->group;
            js << ",\"group_pass\":{\"magic_in\":" << g.magic_in
               << ",\"magic_out\":" << g.magic_out
               << ",\"n_early\":" << g.n_early
               << ",\"n_completed\":" << g.n_completed
               << ",\"cut_before\":" << g.cut_before
               << ",\"cut_after\":" << g.cut_after
               << ",\"area_before\":" << g.area_before
               << ",\"area_after\":" << g.area_after << "}";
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
            const bool has_p50 = (prof_dev && prof_dev->inter_step_count() > 0);
            const double p50 = has_p50 ? prof_dev->inter_step_p50_us() : 0.0;
            js << ",\"hw_report\":";
            hw_dev->write_json(js, p50, has_p50 ? "measured_p50" : "none");
        }
        js << "}";
        return dup_cstr(js.str());
    } catch (const std::exception& e) {
        if (err_out) *err_out = dup_cstr(e.what());
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = dup_cstr("unknown C++ exception in pbc_run_task1_qasm_json");
        return nullptr;
    }
}

char* pbc_run_task2_cap_qasm_json(const char* qasm_text,
                                  const PbcTask2CapOptions* opts_in,
                                  char** err_out) {
    if (err_out) *err_out = nullptr;
    try {
        if (!qasm_text) throw std::invalid_argument("qasm_text must not be NULL");
        PbcTask2CapOptions o = opts_in ? *opts_in : pbc_default_task2_cap_options();
        if (o.cap < 0) throw std::invalid_argument("cap must be nonnegative");
        if (o.threads < 1) throw std::invalid_argument("threads must be at least 1");
        if (o.rus_cap < 1 || o.rus_cap > 52)
            throw std::invalid_argument("rus_cap must be in 1..52");
        if (!std::isfinite(o.precision) || o.precision <= 0.0 || o.precision >= 1.0)
            throw std::invalid_argument("precision must be in (0, 1)");
        if (!std::isfinite(o.confidence) || o.confidence <= 0.0 || o.confidence >= 1.0)
            throw std::invalid_argument("confidence must be in (0, 1)");
        const PivotPolicy pp = decode_c_pivot_policy(o.pivot_policy);
        if (o.reference_backend && o.null_backend)
            throw std::invalid_argument("choose at most one of reference_backend and null_backend");
        const unsigned eff_seed = resolve_effective_seed(o.seed);

        std::lock_guard<std::mutex> api_lock(g_c_api_mutex);

        const bool want_hw = (o.hw_report != 0);
        const bool use_null = (o.null_backend != 0);
        const bool want_prof = (o.profile_latency != 0) || want_hw;
        const bool want_backend = (o.reference_backend != 0) || use_null || want_prof;
        if (want_backend && o.threads != 1)
            throw std::invalid_argument("live/profiling backends require threads == 1");

        ScopedScratchDir wd;
        const std::filesystem::path dir_p = wd.create();
        const std::string dir = dir_p.string() + "/";
        const std::string name = "input";
        {
            std::ofstream f(dir + name + ".qasm");
            if (!f) throw std::runtime_error("failed to stage temporary QASM file");
            f << qasm_text;
        }

        GlobalStateGuard guard;
        pivot_policy_default() = pp;
        target_width_budget() = -1;
        reorder_opt_mode() = ReorderOpt::Width;
        group_rank_cap() = 63;

        ReferenceBackend ref_dev;
        NullBackend null_dev;
        std::unique_ptr<ProfilingBackend> prof_dev;
        std::unique_ptr<HwReportBackend> hw_dev;
        LiveBackend* active = nullptr;
        if (want_backend) {
            LiveBackend& base = use_null ? static_cast<LiveBackend&>(null_dev)
                                         : static_cast<LiveBackend&>(ref_dev);
            if (want_prof) {
                prof_dev = std::make_unique<ProfilingBackend>(
                    base, use_null ? "null-controller" : "cpu-reference");
                if (want_hw) {
                    hw_dev = std::make_unique<HwReportBackend>(*prof_dev);
                    active = hw_dev.get();
                } else {
                    active = prof_dev.get();
                }
            } else {
                active = &base;
            }
        }

        cap::CapOptions co;
        co.cap = o.cap;
        co.backend = active;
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
           << ",\"l1_norm\":" << r.l1_norm
           << ",\"rus_cap\":" << r.rus_cap_used
           << ",\"rus_max_ladders\":" << r.rus_max_ladders
           << ",\"rus_failures\":" << r.rus_failures
           << ",\"rus_failed_shots\":" << r.rus_failed_shots
           << ",\"rus_sys_error_bound\":" << std::scientific << r.rus_sys_error_bound << std::fixed
           << ",\"rus_stat_precision\":" << r.rus_stat_precision
           << ",\"rus_guarantee_valid\":" << (r.rus_guarantee_valid ? "true" : "false");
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
            const bool has_p50 = (prof_dev && prof_dev->inter_step_count() > 0);
            const double p50 = has_p50 ? prof_dev->inter_step_p50_us() : 0.0;
            js << ",\"hw_report\":";
            hw_dev->write_json(js, p50, has_p50 ? "measured_p50" : "none");
        }
        js << "}";
        return dup_cstr(js.str());
    } catch (const std::exception& e) {
        if (err_out) *err_out = dup_cstr(e.what());
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = dup_cstr("unknown C++ exception in pbc_run_task2_cap_qasm_json");
        return nullptr;
    }
}

void pbc_free_string(char* s) {
    std::free(s);
}

}  // extern "C"
