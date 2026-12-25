// Comprehensive v1.0.0 regression suite:
//   1. --hw-report / --target-arch preserve physical backend; --null-backend emits synthetic schema.
//   2. Capped RUS ladder failure propagation across Task 1/2, JSON, C ABI, and CLI; exact exit guard;
//      Task 2 systematic-error budget & cap=0 zero-residual check.
//   3. Incomplete-readout lifetime identity (isolated in build/ scratch dir).
//   4. Concurrent C ABI calls with conflicting options serialized safely.
//   5. Removed legacy CLI flags, --version/-h/--help, strict numeric & missing-value parsing.
//   6. OpenQASM 2 parser hardening (nan/inf/pi/0/hex, semicolons, bounds, duplicate operands/clbits, BOM/CRLF).
//   7. Fair post-reduction DP vs. observed sv_max_live on partial-readout (five_t) & multi-block (mixed) circuits.
//   8. Symmetric CS/CCZ QPD accuracy & --observables edge cases (N=0, zero-expectation Clifford randomization).
//   9. Noisy Task 2 schema hygiene & invalid flag combinations (--mitigate/--blast-radius/rem without readout noise).
//  10. Flag precedence (--target-arch + --max-age, --hw-virt + --cap-w-cx), --json -, effective non-zero seed, orig path.
//  11. Unified single-clock HwReportBackend / RoutedLiveBackend invariants & sc_heavyhex.json topology check.
//  12. Statevector eager >26q pre-allocation guard & MbqcPattern unattached if( guard.
//  13. Python wrapper checks (from_qasm3/from_stim mid-circuit rejection, explicit lib_path error, RUS policy).

#include "../src/hw_profile.h"
#include "../src/hw_report.h"
#include "../src/mbqc_pattern.h"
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
    const fs::path tmp = "build/test_regression_tmp";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const std::string dir = tmp.string() + "/";

    // ------------------------------------------------------------------
    // Test 1: hw_report / target-arch preserve physical backend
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
        std::cout << "[PASS] 1. hw_report / target-arch preserve physical backend; synthetic schema separated\n";
    }

    // ------------------------------------------------------------------
    // Test 2: Capped RUS failure propagation and error budgets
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
        require(json_has_key(r2_bad, "static_samples_ref_status"), "Task 2 JSON missing static_samples_ref_status");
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
        std::cout << "[PASS] 2. RUS failures propagated; exact exit guard; Task 2 systematic budget enforced\n";
    }

    // ------------------------------------------------------------------
    // Test 3: Incomplete-readout lifetime identity (five_t.qasm in tmp)
    // ------------------------------------------------------------------
    {
        fs::copy_file("examples/five_t.qasm", tmp / "five_t.qasm", fs::copy_options::overwrite_existing);
        QuCirc::group_mode_default() = 3; // --two-sided (incomplete readout)
        complete_readouts_mode() = 0;
        pivot_policy_default() = PivotPolicy::Newest;
        ReferenceBackend ref_dev;
        ProfilingBackend prof(ref_dev, "cpu-reference");
        HwReportBackend hwr(prof);
        run_pbc_mbqc_prebuilt(dir, "five_t", "msi", "out", "res",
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
        std::cout << "[PASS] 3. Incomplete-readout lifetime identity (five_t in tmp: prep=5, rr=3, leaked=2, area=11)\n";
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
        std::cout << "[PASS] 4. Concurrent C ABI calls serialized and deterministic\n";
    }

    // ------------------------------------------------------------------
    // Test 5: Removed legacy flags, --version/-h/--help, strict numeric CLI parsing
    // ------------------------------------------------------------------
    {
        require(shell_exit_code("./build/pbc --version > /dev/null 2>&1") == 0, "--version failed");
        require(shell_exit_code("./build/pbc --task1 examples/five_t.qasm -h > /dev/null 2>&1") == 0, "-h after args failed");
        for (const std::string& legacy : {"--precompile", "--h-gadget", "--lc"}) {
            require(shell_exit_code("./build/pbc --task1 examples/five_t.qasm " + legacy + " > /dev/null 2>&1") == 1,
                    "removed flag should exit 1: " + legacy);
        }
        for (const std::string& bad : {
                "--shots abc", "--shots 0", "--threads -1", "--eps-ro nan", "--eps-ro inf",
                "--precision 0", "--precision 1.5", "--confidence 1.0", "--shots"}) {
            require(shell_exit_code("./build/pbc --task1 examples/five_t.qasm " + bad + " > /dev/null 2>&1") != 0,
                    "malformed CLI arg accepted: " + bad);
        }
        std::cout << "[PASS] 5. Legacy flags removed; --version/-h and strict numeric parsing enforced\n";
    }

    // ------------------------------------------------------------------
    // Test 6: OpenQASM 2 parser hardening
    // ------------------------------------------------------------------
    {
        const std::vector<std::pair<std::string, std::string>> bad_circuits = {
            {"bad_version", "OPENQASM 2.00;\nqreg q[1];\ncreg c[1];\nmeasure q[0] -> c[0];\n"},
            {"missing_semi", "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nh q[0]\nmeasure q[0] -> c[0];\n"},
            {"zero_qreg", "OPENQASM 2.0;\nqreg q[0];\ncreg c[1];\n"},
            {"huge_qreg", "OPENQASM 2.0;\nqreg q[9999999999999];\ncreg c[1];\n"},
            {"bad_nan", "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nrz(nan) q[0];\nmeasure q[0] -> c[0];\n"},
            {"bad_inf", "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nrz(inf) q[0];\nmeasure q[0] -> c[0];\n"},
            {"bad_div0", "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nrz(pi/0) q[0];\nmeasure q[0] -> c[0];\n"},
            {"bad_hex", "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nrz(0x1p0) q[0];\nmeasure q[0] -> c[0];\n"},
            {"dup_cx", "OPENQASM 2.0;\nqreg q[2];\ncreg c[2];\ncx q[0],q[0];\nmeasure q[0] -> c[0];\n"},
            {"dup_ccz", "OPENQASM 2.0;\nqreg q[3];\ncreg c[1];\nccz q[0],q[1],q[0];\nmeasure q[0] -> c[0];\n"},
            {"dup_clbit", "OPENQASM 2.0;\nqreg q[2];\ncreg c[2];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[0];\n"},
        };
        for (const auto& [name, body] : bad_circuits) {
            const std::string p = dir + name + ".qasm";
            write_file(p, body);
            require(shell_exit_code("./build/pbc --task1 " + p + " --shots 4 > /dev/null 2>&1") != 0,
                    "parser accepted invalid QASM: " + name);
        }
        // UTF-8 BOM + CRLF + comments + multi-statement line should parse cleanly
        const std::string ok_p = dir + "bom_crlf.qasm";
        write_file(ok_p, "\xEF\xBB\xBFOPENQASM 2.0;\r\n// comment\r\nqreg q[1]; creg c[1];\r\nh q[0]; t q[0]; h q[0];\r\nmeasure q[0]->c[0];\r\n");
        require(shell_exit_code("./build/pbc --task1 " + ok_p + " --shots 4 --seed 7 > /dev/null 2>&1") == 0,
                "parser rejected valid BOM/CRLF/multi-stmt QASM");
        std::cout << "[PASS] 6. OpenQASM 2 parser rejects malformed inputs and normalizes BOM/CRLF/comments\n";
    }

    // ------------------------------------------------------------------
    // Test 7: Fair post-reduction DP matches observed sv_max_live (five_t & mixed)
    // ------------------------------------------------------------------
    {
        auto check_dp_obs = [&](const std::string& path, const std::string& mode, int expected_peak) {
            const std::string dp_out = dir + "dp.json";
            const std::string run_out = dir + "run.json";
            require(shell_exit_code("./build/bench_dp_fair " + path + " --complete-readouts " + mode + " > " + dp_out) == 0,
                    "bench_dp_fair failed on " + path + " " + mode);
            require(shell_exit_code("./build/pbc --task1 " + path + " --mbqc --reorder --complete-readouts " + mode +
                                    " --shots 64 --seed 7 --json " + run_out + " > /dev/null 2>&1") == 0,
                    "pbc failed on " + path + " " + mode);
            const std::string dp_js = read_file(dp_out);
            const std::string run_js = read_file(run_out);
            const int dp_pk = std::stoi(json_raw_field(dp_js, "dp_peak"));
            const int cb_pk = std::stoi(json_raw_field(dp_js, "combined_peak"));
            const int obs_pk = std::stoi(json_raw_field(run_js, "sv_max_live"));
            require(dp_pk == expected_peak && cb_pk == expected_peak && obs_pk == expected_peak,
                    path + " (" + mode + ") expected peak=" + std::to_string(expected_peak) +
                    ", got dp=" + std::to_string(dp_pk) + " comb=" + std::to_string(cb_pk) +
                    " obs=" + std::to_string(obs_pk));
        };
        check_dp_obs("examples/five_t.qasm", "off", 4);
        check_dp_obs("examples/five_t.qasm", "joint", 2);
        check_dp_obs("examples/paper/mixed.qasm", "off", 5);
        check_dp_obs("examples/paper/mixed.qasm", "joint", 5);
        std::cout << "[PASS] 7. Fair DP and observed sv_max_live agree on five_t (4/2) and mixed CS+CCZ (5/5)\n";
    }

    // ------------------------------------------------------------------
    // Test 8: Symmetric CS/CCZ QPD accuracy & --observables edge cases
    // ------------------------------------------------------------------
    {
        const std::string mix_out = dir + "mixed_t2.json";
        require(shell_exit_code("./build/pbc --task2 examples/paper/mixed.qasm --cap 3 --adaptive --opt-sampling "
                                "--precision 0.05 --confidence 0.99 --seed 7 --json " + mix_out + " > /dev/null 2>&1") == 0,
                "mixed.qasm Task 2 failed");
        const double p_mix = std::stod(json_raw_field(read_file(mix_out), "probability"));
        require(std::fabs(p_mix - 0.58838835) < 0.05, "mixed.qasm probability out of tolerance: " + std::to_string(p_mix));

        // Zero-expectation Clifford-reduced observable under --opt-sampling must not produce NaN or bias
        const std::string cl_q = dir + "cl_zero.qasm";
        const std::string cl_o = dir + "cl_zero.obs";
        const std::string cl_out = dir + "cl_zero.json";
        write_file(cl_q, "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\nh q[0];\nt q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n");
        write_file(cl_o, "1.0 Z0\n");
        require(shell_exit_code("./build/pbc --task2 " + cl_q + " --cap 1 --observables " + cl_o +
                                " --opt-sampling --precision 0.05 --confidence 0.99 --seed 7 --json " + cl_out +
                                " > /dev/null 2>&1") == 0, "Clifford zero-expectation batch failed");
        const std::string cl_js = read_file(cl_out);
        require(cl_js.find("nan") == std::string::npos && cl_js.find("NaN") == std::string::npos,
                "NaN in Clifford batch output: " + cl_js);
        const double est_z0 = std::stod(json_raw_field(cl_js, "weighted_sum"));
        require(std::fabs(est_z0) < 0.12, "Clifford <Z0> on |+0> biased: " + std::to_string(est_z0));
        // Shipped TFIM-6 15-term QWC batch example
        const std::string tfim_out = dir + "tfim6_batch.json";
        require(shell_exit_code("./build/pbc --task2 examples/tfim6.qasm --cap 2 --adaptive --opt-sampling "
                                "--observables examples/observables_tfim6.txt --precision 0.05 --confidence 0.99 "
                                "--seed 7 --json " + tfim_out + " > /dev/null 2>&1") == 0, "tfim6 batch failed");
        require(std::stoi(json_raw_field(read_file(tfim_out), "n_groups")) == 2, "tfim6 should pack into 2 QWC groups");
        std::cout << "[PASS] 8. Symmetric CS/CCZ QPD and --observables edge cases verified\n";
    }

    // ------------------------------------------------------------------
    // Test 9: Noisy Task 2 schema & invalid mitigation/blast-radius flags
    // ------------------------------------------------------------------
    {
        const std::string one_q = dir + "one_t.qasm";
        const std::string noisy_out = dir + "noisy_t2.json";
        write_file(one_q, "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\nh q[0];\nt q[0];\nh q[0];\nmeasure q[0] -> c[0];\n");
        require(shell_exit_code("./build/pbc --task2 " + one_q + " --cap 1 --adaptive --opt-sampling --precision 0.05 "
                                "--confidence 0.99 --seed 7 --noisy-backend --eps-ro 0.2 --json " + noisy_out +
                                " > /dev/null 2>&1") == 0, "noisy Task 2 failed");
        const std::string njs = read_file(noisy_out);
        require(!json_has_key(njs, "confidence") && !json_has_key(njs, "precision"),
                "noisy Task 2 must omit ideal confidence/precision: " + njs);
        require(json_raw_field(njs, "result_kind") == "\"noisy\"", "noisy Task 2 must set result_kind=noisy");
        require(shell_exit_code("./build/pbc --task2 " + one_q + " --cap 1 --noisy-backend --mitigate pec > /dev/null 2>&1") != 0,
                "Task 2 must reject --mitigate");
        require(shell_exit_code("./build/pbc --task2 " + one_q + " --cap 1 --noisy-backend --blast-radius > /dev/null 2>&1") != 0,
                "Task 2 must reject --blast-radius");
        require(shell_exit_code("./build/pbc --task1 " + one_q + " --shots 10 --noisy-backend --noise-only 2q --mitigate rem > /dev/null 2>&1") != 0,
                "Task 1 must reject --mitigate rem when readout noise is disabled");
        // Task 2 cap=0 on RUS circuit: zero residual RUS rotations => valid guarantee even at rus_cap=1
        const std::string rus_q = dir + "rus_cap0.qasm";
        const std::string c0_out = dir + "rus_cap0.json";
        write_file(rus_q, "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\nh q[0];\nrz(0.5) q[0];\nh q[0];\nmeasure q[0] -> c[0];\n");
        require(shell_exit_code("./build/pbc --task2 " + rus_q + " --cap 0 --rus-cap 1 --precision 0.05 --confidence 0.99 "
                                "--seed 7 --json " + c0_out + " > /dev/null 2>&1") == 0,
                "Task 2 cap=0 RUS should exit 0 (0 residual RUS gates)");
        const std::string c0_js = read_file(c0_out);
        require(json_raw_field(c0_js, "rus_guarantee_valid") == "true", "cap=0 RUS guarantee should be valid");
        std::cout << "[PASS] 9. Noisy Task 2 schema, invalid flag guards, and cap=0 RUS budget verified\n";
    }

    // ------------------------------------------------------------------
    // Test 10: Flag precedence, --json -, effective non-zero seed, original path
    // ------------------------------------------------------------------
    {
        const std::string j_out = dir + "stdout_json.json";
        require(shell_exit_code("./build/pbc --task1 examples/five_t.qasm --shots 8 --seed 0 --max-age 12 "
                                "--target-arch sc-heavyhex --json - > " + j_out + " 2>/dev/null") == 0,
                "--json - failed");
        const std::string js = read_file(j_out);
        require(!js.empty() && js.front() == '{', "--json - stdout polluted with prose: " + js.substr(0, 80));
        require(std::stoul(json_raw_field(js, "seed")) != 0, "effective seed must be non-zero for --seed 0");
        require(json_raw_field(js, "circuit").find("five_t.qasm") != std::string::npos,
                "JSON circuit path should record original input path: " + json_raw_field(js, "circuit"));
        require(json_has_key(js, "version"), "JSON missing version field");
        std::cout << "[PASS] 10. --json - cleanliness, effective seed, original path, and version field verified\n";
    }

    // ------------------------------------------------------------------
    // Test 11: Unified single-clock HwReport invariants & sc_heavyhex.json topology
    // ------------------------------------------------------------------
    {
        const auto prof = hw::load_device_profile_json("profiles/sc_heavyhex.json");
        require(prof.n_qubits == 65 && prof.edges.size() == 69,
                "sc_heavyhex.json expected 65 qubits and 69 edges");
        for (const auto& e : prof.edges) {
            require(!((e.u == 1 && e.v == 2) || (e.u == 2 && e.v == 1)), "spurious (1,2) edge present in sc_heavyhex.json");
        }
        const std::string hw_out = dir + "hw_clock.json";
        const std::string hw_out2 = dir + "hw_clock2.json";
        require(shell_exit_code("./build/pbc --task1 examples/five_t.qasm --mbqc --reorder --null-backend "
                                "--profile-latency --hw-report --ctrl-step-us 0.25 --target-arch sc-heavyhex --shots 10 --seed 7 "
                                "--json " + hw_out + " > /dev/null 2>&1") == 0, "hw-report run 1 failed");
        require(shell_exit_code("./build/pbc --task1 examples/five_t.qasm --mbqc --reorder --null-backend "
                                "--profile-latency --hw-report --ctrl-step-us 0.25 --target-arch sc-heavyhex --shots 10 --seed 7 "
                                "--json " + hw_out2 + " > /dev/null 2>&1") == 0, "hw-report run 2 failed");
        const std::string hjs = read_file(hw_out);
        const std::string hjs2 = read_file(hw_out2);
        require(hjs.find("\"heuristic_survival_proxy\"") != std::string::npos, "missing heuristic_survival_proxy key");
        require(hjs.find("\"heuristic_error_proxy\"") == std::string::npos, "old heuristic_error_proxy key still present");
        require(hjs.find("\"est_shot_fidelity\"") == std::string::npos, "deprecated est_shot_fidelity key still present");
        require(hjs.find("\"ctrl_step_source\":\"user\"") != std::string::npos, "missing ctrl_step_source=user");
        require(hjs.find("\"hw_only_shot_ms\"") != std::string::npos, "missing hw_only_shot_ms");
        // Verify hw_report slice is byte-identical across repeated runs with pinned --ctrl-step-us.
        const auto pos1 = hjs.find("\"hw_report\":[");
        const auto end1 = hjs.find("],\"routed_report\":", pos1);
        const auto pos2 = hjs2.find("\"hw_report\":[");
        const auto end2 = hjs2.find("],\"routed_report\":", pos2);
        require(pos1 != std::string::npos && end1 != std::string::npos &&
                pos2 != std::string::npos && end2 != std::string::npos &&
                hjs.substr(pos1, end1 - pos1) == hjs2.substr(pos2, end2 - pos2),
                "pinned --ctrl-step-us hw_report not byte-identical across runs");
        // Verify BK8: all-to-all 4096q loads fast without O(N^2) blowup, and invalid profiles are rejected.
        {
            const auto a4096 = hw::parse_device_profile_json(
                "{\"name\":\"dense4096\",\"topology\":\"all-to-all\",\"n_qubits\":4096}");
            require(a4096.is_complete && a4096.hop(0, 4095) == 1 && a4096.mean_degree() == 4095.0,
                    "all-to-all 4096 fast path failed");
            auto expect_bad_prof = [&](const std::string& js, const char* label) {
                bool threw = false;
                try { (void)hw::parse_device_profile_json(js); } catch (const std::exception&) { threw = true; }
                require(threw, std::string("expected rejection for bad profile: ") + label);
            };
            expect_bad_prof("{\"name\":\"g\",\"topology\":\"grid:3000x3000\"}", "grid:3000x3000");
            expect_bad_prof("{\"name\":\"z\",\"topology\":\"qccd-zones:1x5000\"}", "qccd:1x5000");
            expect_bad_prof("{\"name\":\"a\",\"arch_preset\":\"sc-heavy-hex\",\"topology\":\"line\",\"n_qubits\":4}", "arch_preset typo");
            expect_bad_prof("{\"name\":\"d\",\"topology\":\"line\",\"n_qubits\":4,\"qubits\":[{\"id\":1,\"t2_us\":10},{\"id\":1,\"t2_us\":20}]}", "dup qubit id");
            expect_bad_prof("{\"name\":\"t\",\"topology\":\"line\",\"n_qubits\":4,\"t2_us\":0}", "t2_us=0");
            expect_bad_prof("{\"name\":\"e\",\"topology\":\"custom\",\"n_qubits\":3,\"edges\":[[0,1],[1,0],[1,2]]}", "dup edge");
        }
        std::cout << "[PASS] 11. Single-clock deterministic hw_report, heuristic_survival_proxy, and hw_profile guards verified\n";
    }

    // ------------------------------------------------------------------
    // Test 12: Statevector eager >26q guard & MbqcPattern unattached if( guard
    // ------------------------------------------------------------------
    {
        std::ostringstream big;
        big << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[28];\ncreg c[28];\n";
        for (int q = 0; q < 28; ++q) big << "h q[" << q << "];\nt q[" << q << "];\nh q[" << q << "];\n";
        for (int q = 0; q < 28; ++q) big << "measure q[" << q << "] -> c[" << q << "];\n";
        const std::string big_p = dir + "big28.qasm";
        write_file(big_p, big.str());
        require(shell_exit_code("./build/pbc --task1 " + big_p + " --sv-mode eager --shots 1 --seed 7 > /dev/null 2>&1") != 0,
                "--sv-mode eager >26q must fail cleanly before allocation");
        bool threw = false;
        try {
            MsiResult bad_msi{};
            bad_msi.circuit_list = {"OPENQASM 2.0;", "qreg q_stab[1];", "creg c_stab[1];", "if(c_stab[0]==1) x q_stab[0];"};
            bad_msi.q_count = 1;
            bad_msi.t_count = 0;
            (void)MbqcPattern::from_msi(bad_msi);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "MbqcPattern failed to reject unattached if( line");
        std::cout << "[PASS] 12. Statevector eager >26q guard and MbqcPattern unattached-if guard verified\n";
    }

    // ------------------------------------------------------------------
    // Test 13: Python wrapper invariants (from_qasm3/from_stim, lib_path, RUS)
    // ------------------------------------------------------------------
    {
        const std::string py_check =
            "python3 -B -c \""
            "import sys; sys.path.insert(0, 'python'); "
            "from pbc_minmem import PbcMinMem, from_qasm3, from_stim; "
            "ok = False\n"
            "try:\n"
            "    from_qasm3('OPENQASM 3.0;\\nqubit[1] q;\\nbit[1] c;\\nt q[0];\\nc[0] = measure q[0];\\nx q[0];\\n')\n"
            "except ValueError:\n"
            "    ok = True\n"
            "assert ok, 'from_qasm3 did not reject post-measurement gate'\n"
            "q2_ol = from_qasm3('OPENQASM 3.0; include \\\"stdgates.inc\\\"; qubit[1] q; bit[1] c; x q[0]; c[0] = measure q[0];')\n"
            "assert 'x q[0];' in q2_ol and 'measure q[0] -> c[0];' in q2_ol, q2_ol\n"
            "q2_qs = from_qasm3('include \\\"a;b.inc\\\"; qubit[1] q; bit[1] c; x q[0]; // cmt; x\\nc[0] = measure q[0];')\n"
            "assert 'x q[0];' in q2_qs, q2_qs\n"
            "ok = False\n"
            "try:\n"
            "    from_stim('T 0\\nM 0\\nX 0\\n')\n"
            "except ValueError:\n"
            "    ok = True\n"
            "assert ok, 'from_stim did not reject post-measurement gate'\n"
            "ok = False\n"
            "try:\n"
            "    PbcMinMem(lib_path='./does-not-exist-lib')\n"
            "except FileNotFoundError:\n"
            "    ok = True\n"
            "assert ok, 'invalid lib_path did not raise FileNotFoundError'\n"
            "p = PbcMinMem()\n"
            "assert p.backend == 'ctypes', p.backend\n"
            "r = 'OPENQASM 2.0;\\ninclude \\\"qelib1.inc\\\";\\nqreg q[1];\\ncreg c[1];\\nh q[0];\\nt q[0];\\nh q[0];\\nrz(0.5) q[0];\\nh q[0];\\nmeasure q[0] -> c[0];\\n'\n"
            "ok = False\n"
            "try:\n"
            "    p.sample(r, shots=200, seed=7, rus_cap=1)\n"
            "except RuntimeError:\n"
            "    ok = True\n"
            "assert ok, 'ctypes sample did not raise on RUS failure'\n"
            "d = p.sample(r, shots=200, seed=7, rus_cap=1, allow_rus_failure=True)\n"
            "assert d['rus_failed_shots'] > 0\n"
            "\"";
        require(shell_exit_code(py_check) == 0, "Python wrapper regression checks failed");
        std::cout << "[PASS] 13. Python wrapper invariants verified\n";
    }

    fs::remove_all(tmp);
    std::cout << "ALL REGRESSION TESTS PASSED\n";
    return 0;
}
