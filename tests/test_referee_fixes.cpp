// Regression suite for the 21 December 2026 referee report fixes:
//   1. Item 12: --hw-report / --target-arch preserve ReferenceBackend (never
//      silently switch to NullBackend); --null-backend emits synthetic schema
//      with no physical histogram, probability, or confidence claim.
//   2. Item 13: Capped RUS ladder failures propagate across Task 1/Task 2,
//      JSON, C ABI, and CLI; exact mode exits non-zero (unless --allow-rus-failure);
//      bounded Task 2 enforces sys_error_bound = min(1, Lambda_abs * min(1, L*2^-h))
//      and invalidates confidence when sys_error_bound >= precision.
//   3. Item 16a: Incomplete-readout lifetime identity includes residual slots
//      discarded at shot end (five_t.qasm --two-sided seed 7: area 11, count 5).
//   4. Item 16b: Concurrent C ABI calls with conflicting options are serialized
//      safely and match deterministic single-threaded baselines bit-for-bit.

#include "../src/hw_report.h"
#include "../src/pbc_c_api.h"
#include "../src/pbc_compiler.h"
#include "../src/profiling_backend.h"
#include "../src/reference_backend.h"
#include "../src/rot_reduce.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    require(static_cast<bool>(f), "cannot open file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void write_file(const std::string& path, const std::string& body) {
    std::ofstream f(path);
    require(static_cast<bool>(f), "cannot write file: " + path);
    f << body;
}

std::string json_raw_field(const std::string& js, const std::string& key) {
    const std::string pat = "\"" + key + "\":";
    const size_t pos = js.find(pat);
    if (pos == std::string::npos) return "";
    size_t i = pos + pat.size();
    if (i < js.size() && js[i] == '{') {
        int depth = 0;
        size_t j = i;
        for (; j < js.size(); ++j) {
            if (js[j] == '{') ++depth;
            else if (js[j] == '}') {
                if (--depth == 0) return js.substr(i, j - i + 1);
            }
        }
        return "";
    }
    if (i < js.size() && js[i] == '"') {
        const size_t j = js.find('"', i + 1);
        return (j == std::string::npos) ? "" : js.substr(i, j - i + 1);
    }
    size_t j = i;
    while (j < js.size() && js[j] != ',' && js[j] != '}') ++j;
    return js.substr(i, j - i);
}

bool json_has_key(const std::string& js, const std::string& key) {
    return js.find("\"" + key + "\":") != std::string::npos;
}

int shell_exit_code(const std::string& cmd) {
    const int st = std::system(cmd.c_str());
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

std::string call_t1(const std::string& qasm, const PbcTask1Options& o) {
    char* err = nullptr;
    char* out = pbc_run_task1_qasm_json(qasm.c_str(), &o, &err);
    if (!out) {
        const std::string msg = err ? err : "unknown error";
        if (err) pbc_free_string(err);
        require(false, "pbc_run_task1_qasm_json failed: " + msg);
    }
    std::string s(out);
    pbc_free_string(out);
    return s;
}

std::string call_t2(const std::string& qasm, const PbcTask2CapOptions& o) {
    char* err = nullptr;
    char* out = pbc_run_task2_cap_qasm_json(qasm.c_str(), &o, &err);
    if (!out) {
        const std::string msg = err ? err : "unknown error";
        if (err) pbc_free_string(err);
        require(false, "pbc_run_task2_cap_qasm_json failed: " + msg);
    }
    std::string s(out);
    pbc_free_string(out);
    return s;
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp = "build/test_referee_fixes_tmp";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const std::string dir = tmp.string() + "/";

    // ------------------------------------------------------------------
    // Test 1: Item 12 — hw_report / target-arch preserve physical backend
    // ------------------------------------------------------------------
    {
        const std::string interf = read_file("examples/interference.qasm");
        PbcTask1Options o0 = pbc_default_task1_options();
        o0.shots = 2000;
        o0.seed = 7;
        o0.hw_report = 0;
        const std::string s0 = call_t1(interf, o0);

        PbcTask1Options o1 = o0;
        o1.hw_report = 1;
        const std::string s1 = call_t1(interf, o1);

        require(json_raw_field(s0, "synthetic") == "false", "Task 1 base should not be synthetic");
        require(json_raw_field(s1, "synthetic") == "false", "Task 1 hw_report should stay physical");
        require(json_raw_field(s1, "result_kind") == "\"physical\"", "Task 1 hw_report result_kind mismatch");
        require(json_has_key(s1, "hw_report"), "Task 1 hw_report missing hw_report array");
        require(json_raw_field(s0, "histogram") == json_raw_field(s1, "histogram"),
                "Task 1 hw_report changed physical histogram:\n" + s0 + "\nvs\n" + s1);

        PbcTask1Options on = o1;
        on.null_backend = 1;
        const std::string sn = call_t1(interf, on);
        require(json_raw_field(sn, "synthetic") == "true", "Task 1 null_backend must be synthetic");
        require(json_raw_field(sn, "result_kind") == "\"synthetic_profile\"", "Task 1 null result_kind mismatch");
        require(!json_has_key(sn, "histogram"), "Task 1 null_backend must omit histogram: " + sn);

        // Task 2: e2e_ising6x3.qasm
        const std::string ising = read_file("tests/cap/e2e_ising6x3.qasm");
        PbcTask2CapOptions t2_0 = pbc_default_task2_cap_options();
        t2_0.cap = 2;
        t2_0.precision = 0.05;
        t2_0.confidence = 0.99;
        t2_0.seed = 7;
        t2_0.hw_report = 0;
        const std::string r2_0 = call_t2(ising, t2_0);

        PbcTask2CapOptions t2_1 = t2_0;
        t2_1.hw_report = 1;
        const std::string r2_1 = call_t2(ising, t2_1);

        require(json_raw_field(r2_1, "synthetic") == "false", "Task 2 hw_report should stay physical");
        require(json_raw_field(r2_0, "probability") == json_raw_field(r2_1, "probability"),
                "Task 2 hw_report changed probability: " + r2_0 + " vs " + r2_1);
        require(json_has_key(r2_1, "confidence"), "Task 2 physical run must include confidence");
        require(json_has_key(r2_1, "hw_report"), "Task 2 hw_report missing hw_report array");

        PbcTask2CapOptions t2_n = t2_1;
        t2_n.null_backend = 1;
        const std::string r2_n = call_t2(ising, t2_n);
        require(json_raw_field(r2_n, "synthetic") == "true", "Task 2 null_backend must be synthetic");
        require(!json_has_key(r2_n, "probability"), "Task 2 null_backend must omit probability");
        require(!json_has_key(r2_n, "expectation_z"), "Task 2 null_backend must omit expectation_z");
        require(!json_has_key(r2_n, "confidence"), "Task 2 null_backend must omit confidence");

        // CLI checks for --hw-report, --target-arch, and --null-backend
        const std::string j_phys = dir + "t1_hwr.json";
        const std::string j_null = dir + "t1_null.json";
        const std::string j_arch = dir + "t1_arch.json";
        require(shell_exit_code("./build/pbc --task1 examples/interference.qasm --mbqc --reorder --shots 500 --seed 7 --hw-report --json " + j_phys + " > /dev/null") == 0,
                "CLI Task 1 --hw-report failed");
        require(shell_exit_code("./build/pbc --task1 examples/interference.qasm --mbqc --reorder --shots 500 --seed 7 --target-arch sc-heavyhex --json " + j_arch + " > /dev/null") == 0,
                "CLI Task 1 --target-arch failed");
        require(shell_exit_code("./build/pbc --task1 examples/interference.qasm --mbqc --reorder --shots 500 --seed 7 --hw-report --null-backend --json " + j_null + " > /dev/null") == 0,
                "CLI Task 1 --null-backend failed");
        const std::string jp = read_file(j_phys), ja = read_file(j_arch), jn = read_file(j_null);
        require(json_raw_field(jp, "synthetic") == "false" && json_has_key(jp, "histogram"), "CLI --hw-report not physical");
        require(json_raw_field(ja, "synthetic") == "false" && json_has_key(ja, "histogram"), "CLI --target-arch not physical");
        require(json_raw_field(jn, "synthetic") == "true" && !json_has_key(jn, "histogram"), "CLI --null-backend leaked histogram");
        std::cout << "[PASS] 1. Item 12: hw_report / target-arch preserve physical backend; synthetic schema separated\n";
    }

    // ------------------------------------------------------------------
    // Test 2: Item 13 — Capped RUS failure propagation and error budgets
    // ------------------------------------------------------------------
    {
        const std::string rus_qasm =
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\n"
            "h q[0];\nt q[0];\nh q[0];\nrz(0.5) q[0];\nh q[0];\nmeasure q[0] -> c[0];\n";
        const std::string rus_path = dir + "rus_ref.qasm";
        write_file(rus_path, rus_qasm);
        const double p_ideal = 0.5 * (1.0 - std::sin(0.5) / std::sqrt(2.0));

        // Task 1 C ABI: rus_cap=1 vs rus_cap=20
        PbcTask1Options o1_bad = pbc_default_task1_options();
        o1_bad.shots = 2000;
        o1_bad.seed = 7;
        o1_bad.rus_cap = 1;
        const std::string rs1 = call_t1(rus_qasm, o1_bad);
        require(std::stoi(json_raw_field(rs1, "rus_failures")) > 0, "Task 1 rus_cap=1 must report rus_failures > 0");
        require(std::stoi(json_raw_field(rs1, "rus_failed_shots")) > 0, "Task 1 rus_cap=1 must report rus_failed_shots > 0");
        require(json_raw_field(rs1, "rus_exact_ok") == "false", "Task 1 rus_cap=1 must set rus_exact_ok=false");
        require(std::fabs(std::stod(json_raw_field(rs1, "rus_failure_prob_bound")) - 0.5) < 1e-6,
                "Task 1 rus_cap=1 bound != 0.5: " + rs1);

        PbcTask1Options o1_ok = o1_bad;
        o1_ok.rus_cap = 20;
        const std::string rs20 = call_t1(rus_qasm, o1_ok);
        require(std::stoi(json_raw_field(rs20, "rus_failures")) == 0, "Task 1 rus_cap=20 unexpected failures");
        require(json_raw_field(rs20, "rus_exact_ok") == "true", "Task 1 rus_cap=20 rus_exact_ok should be true");

        // Task 1 CLI exits with code 2 on RUS failure unless --allow-rus-failure is given
        const std::string j_rus1 = dir + "t1_rus1.json";
        const int rc_fail = shell_exit_code("./build/pbc --task1 " + rus_path + " --mbqc --reorder --shots 500 --seed 7 --rus-cap 1 --json " + j_rus1 + " > /dev/null 2>&1");
        require(rc_fail == 2, "CLI Task 1 with rus_cap=1 expected exit code 2, got " + std::to_string(rc_fail));
        require(json_raw_field(read_file(j_rus1), "rus_exact_ok") == "false", "CLI Task 1 JSON missing rus_exact_ok=false");
        const int rc_allow = shell_exit_code("./build/pbc --task1 " + rus_path + " --mbqc --reorder --shots 500 --seed 7 --rus-cap 1 --allow-rus-failure > /dev/null 2>&1");
        require(rc_allow == 0, "CLI Task 1 --allow-rus-failure should exit 0");

        // Task 2 C ABI: rus_cap=1 vs rus_cap=20
        PbcTask2CapOptions o2_bad = pbc_default_task2_cap_options();
        o2_bad.cap = 2;
        o2_bad.adaptive = 1;
        o2_bad.opt_sampling = 1;
        o2_bad.precision = 0.02;
        o2_bad.confidence = 0.99;
        o2_bad.seed = 7;
        o2_bad.rus_cap = 1;
        const std::string r2_bad = call_t2(rus_qasm, o2_bad);
        require(std::stoi(json_raw_field(r2_bad, "rus_failures")) > 0, "Task 2 rus_cap=1 must report rus_failures > 0");
        require(json_raw_field(r2_bad, "rus_guarantee_valid") == "false", "Task 2 rus_cap=1 must invalidate guarantee");
        require(std::stod(json_raw_field(r2_bad, "rus_sys_error_bound")) >= 0.5, "Task 2 rus_cap=1 sys_error_bound < 0.5");
        require(!json_has_key(r2_bad, "confidence"), "Task 2 rus_cap=1 must omit confidence claim: " + r2_bad);

        PbcTask2CapOptions o2_ok = o2_bad;
        o2_ok.rus_cap = 20;
        const std::string r2_ok = call_t2(rus_qasm, o2_ok);
        require(std::stoi(json_raw_field(r2_ok, "rus_failures")) == 0, "Task 2 rus_cap=20 unexpected failures");
        require(json_raw_field(r2_ok, "rus_guarantee_valid") == "true", "Task 2 rus_cap=20 guarantee should be valid");
        require(std::stod(json_raw_field(r2_ok, "rus_sys_error_bound")) < 1e-5, "Task 2 rus_cap=20 sys_error_bound too large");
        require(json_has_key(r2_ok, "confidence"), "Task 2 rus_cap=20 must include confidence");
        const double p_est = std::stod(json_raw_field(r2_ok, "probability"));
        require(std::fabs(p_est - p_ideal) < 0.02, "Task 2 rus_cap=20 estimate far from ideal");

        // Task 2 CLI exits with code 2 when rus_cap=1
        const int rc_t2 = shell_exit_code("./build/pbc --task2 " + rus_path + " --cap 2 --adaptive --opt-sampling --precision 0.02 --confidence 0.99 --seed 7 --rus-cap 1 > /dev/null 2>&1");
        require(rc_t2 == 2, "CLI Task 2 with rus_cap=1 expected exit code 2, got " + std::to_string(rc_t2));
        std::cout << "[PASS] 2. Item 13: RUS failures propagated; exact exit guard; Task 2 systematic budget enforced\n";
    }

    // ------------------------------------------------------------------
    // Test 3: Item 16a — Incomplete-readout lifetime identity (five_t.qasm)
    // ------------------------------------------------------------------
    {
        QuCirc::group_mode_default() = 3; // --two-sided (incomplete readout)
        complete_readouts_mode() = 0;
        pivot_policy_default() = PivotPolicy::Newest;
        ReferenceBackend ref_dev;
        ProfilingBackend prof(ref_dev, "cpu-reference");
        HwReportBackend hwr(prof);
        run_pbc_mbqc_prebuilt("examples/", "five_t", "msi", "out", "res",
                              1, 0, false, -1, 7, 1, false, 20, SvMode::Compressed, nullptr, &hwr);
        const uint64_t prep = prof.prepared_qubits();
        const uint64_t rr = prof.read_release();
        const uint64_t leaked = prof.leaked_qubits();
        const uint64_t area = prof.qubit_step_area();
        const uint64_t ret_area = prof.retained_step_area();
        const uint64_t lcnt = prof.lifetime_count();
        const uint64_t lsum = static_cast<uint64_t>(std::llround(prof.lifetime_sum()));
        require(prep == 5 && rr == 3 && leaked == 2,
                "five_t two-sided expected prep=5, rr=3, leaked=2; got " +
                std::to_string(prep) + "," + std::to_string(rr) + "," + std::to_string(leaked));
        require(area == 11, "five_t two-sided expected area=11, got " + std::to_string(area));
        require(lcnt == prep, "lifetime_count != prepared_qubits");
        require(lsum == area, "lifetime_sum != qubit_step_area: " + std::to_string(lsum) + " vs " + std::to_string(area));
        require(ret_area == area - rr, "retained_step_area identity failed");
        QuCirc::group_mode_default() = 0;
        std::cout << "[PASS] 3. Item 16a: Incomplete-readout lifetime identity (five_t: prep=5, rr=3, leaked=2, area=sum=11)\n";
    }

    // ------------------------------------------------------------------
    // Test 4: Item 16b — Concurrent C ABI calls with conflicting options
    // ------------------------------------------------------------------
    {
        const std::string five_t = read_file("examples/five_t.qasm");
        const std::string ising = read_file("tests/cap/e2e_ising6x3.qasm");

        PbcTask1Options oA = pbc_default_task1_options();
        oA.shots = 200; oA.group_mode = 4; oA.complete_readouts = 0; oA.pivot_policy = 0; oA.seed = 11;
        PbcTask1Options oB = pbc_default_task1_options();
        oB.shots = 200; oB.group_mode = 4; oB.complete_readouts = 3; oB.pivot_policy = 1; oB.min_area = 1; oB.seed = 13;
        PbcTask1Options oC = pbc_default_task1_options();
        oC.shots = 200; oC.group_mode = 3; oC.complete_readouts = 0; oC.pivot_policy = 0; oC.seed = 17;
        PbcTask2CapOptions oD = pbc_default_task2_cap_options();
        oD.cap = 2; oD.precision = 0.05; oD.confidence = 0.99; oD.pivot_policy = 1; oD.seed = 19;

        const std::string baseA = call_t1(five_t, oA);
        const std::string baseB = call_t1(five_t, oB);
        const std::string baseC = call_t1(five_t, oC);
        const std::string baseD = call_t2(ising, oD);
        // Compare deterministic scientific fields (ignore wall-clock timing fields).
        auto sig_t1 = [](const std::string& js) {
            return json_raw_field(js, "live_probe") + "|" + json_raw_field(js, "complete_readouts") +
                   "|" + json_raw_field(js, "group_mode") + "|" + json_raw_field(js, "pivot_policy") +
                   "|" + json_raw_field(js, "histogram");
        };
        auto sig_t2 = [](const std::string& js) {
            return json_raw_field(js, "probability") + "|" + json_raw_field(js, "samples") +
                   "|" + json_raw_field(js, "live_max") + "|" + json_raw_field(js, "pivot_policy");
        };
        const std::string refA = sig_t1(baseA), refB = sig_t1(baseB), refC = sig_t1(baseC), refD = sig_t2(baseD);

        std::atomic<int> failures{0};
        auto run_loop = [&](int id) {
            for (int k = 0; k < 6; ++k) {
                if (id == 0 && sig_t1(call_t1(five_t, oA)) != refA) ++failures;
                if (id == 1 && sig_t1(call_t1(five_t, oB)) != refB) ++failures;
                if (id == 2 && sig_t1(call_t1(five_t, oC)) != refC) ++failures;
                if (id == 3 && sig_t2(call_t2(ising, oD)) != refD) ++failures;
            }
        };
        std::vector<std::thread> ts;
        for (int id = 0; id < 4; ++id) ts.emplace_back(run_loop, id);
        for (auto& t : ts) t.join();
        require(failures.load() == 0, "Concurrent C ABI calls raced! failures=" + std::to_string(failures.load()));
        std::cout << "[PASS] 4. Item 16b: Concurrent C ABI calls serialized and deterministic\n";
    }

    fs::remove_all(tmp);
    std::cout << "ALL REFEREE FIX TESTS PASSED\n";
    return 0;
}
