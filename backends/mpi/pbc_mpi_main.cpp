// pbc_mpi_main.cpp — MPI distributed Task 1 runner & self-test for PBC-MinMem.

#include "mpi_live_backend.h"
#include "pbc_compiler.h"
#include "reference_backend.h"

#include <mpi.h>

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

static int run_self_test(MPI_Comm comm, int rank, int size) {
    namespace fs = std::filesystem;
    if (size < 1 || (size & (size - 1)) != 0) {
        if (rank == 0) std::cerr << "Error: MPI rank count must be a power of 2 (got " << size << ")\n";
        return 1;
    }
    const std::string scratch = "/tmp/pbc_mpi_selftest_" + std::to_string(getpid()) + "_r" + std::to_string(rank);
    fs::create_directories(scratch);

    auto check_qasm = [&](const char* name, const char* qasm, int shots, int group_mode, PivotPolicy pol) -> bool {
        {
            std::ofstream f(scratch + "/" + name + ".qasm");
            f << qasm;
        }
        MPI_Barrier(comm);
        QuCirc::group_mode_default() = group_mode;
        pivot_policy_default() = pol;
        MpiStatevectorBackend mpi_be(comm);
        auto r_mpi = run_pbc_mbqc_prebuilt(scratch + "/", name, "MSI_m", "C_m", "R_m",
                                           shots, 0, false, -1, 7u, 1, false, 20, SvMode::Compressed,
                                           nullptr, &mpi_be);
        bool ok = true;
        if (rank == 0) {
            ReferenceBackend ref_be;
            auto r_ref = run_pbc_mbqc_prebuilt(scratch + "/", name, "MSI_r", "C_r", "R_r",
                                               shots, 0, false, -1, 7u, 1, false, 20, SvMode::Compressed,
                                               nullptr, &ref_be);
            ok = (r_mpi.histogram == r_ref.histogram);
            if (!ok) {
                std::cerr << "FAIL " << name << " (pivot="
                          << (pol == PivotPolicy::Oldest ? "oldest" : "newest")
                          << ") MPI histogram != ReferenceBackend\n";
            } else {
                std::cout << "  MPI(" << size << "r) " << name << " ["
                          << (pol == PivotPolicy::Oldest ? "oldest" : "newest")
                          << "] peak_live=" << mpi_be.peak_live() << " OK\n";
            }
        }
        int ok_i = ok ? 1 : 0;
        MPI_Bcast(&ok_i, 1, MPI_INT, 0, comm);
        return ok_i != 0;
    };

    const char* five_t =
        "OPENQASM 2.0;\ninclude \"qelib1.h\";\nqreg q[4];\ncreg c[4];\n"
        "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
        "cx q[0],q[1];\ncx q[1],q[2];\ncx q[2],q[3];\n"
        "t q[0];\nt q[1];\ntdg q[2];\nt q[3];\n"
        "h q[0];\nh q[1];\ncx q[0],q[2];\nt q[2];\nh q[2];\n"
        "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\nmeasure q[3] -> c[3];\n";

    const char* cs_ccz =
        "OPENQASM 2.0;\ninclude \"qelib1.h\";\nqreg q[4];\ncreg c[4];\n"
        "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
        "cs q[0],q[1];\nccz q[1],q[2],q[3];\nh q[0];\nh q[2];\n"
        "cx q[0],q[3];\nt q[3];\nh q[3];\ncs q[2],q[3];\nh q[2];\nh q[3];\n"
        "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\nmeasure q[3] -> c[3];\n";

    const char* w10 =
        "OPENQASM 2.0;\ninclude \"qelib1.h\";\nqreg q[10];\ncreg c[10];\n"
        "h q[0];\nh q[1];\nh q[2];\nh q[3];\nh q[4];\nh q[5];\nh q[6];\nh q[7];\nh q[8];\nh q[9];\n"
        "t q[0];\nt q[1];\nt q[2];\nt q[3];\nt q[4];\nt q[5];\nt q[6];\nt q[7];\nt q[8];\nt q[9];\n"
        "cx q[0],q[1];\ncx q[2],q[3];\ncx q[4],q[5];\ncx q[6],q[7];\ncx q[8],q[9];\n"
        "cx q[1],q[2];\ncx q[3],q[4];\ncx q[5],q[6];\ncx q[7],q[8];\n"
        "h q[0];\nh q[1];\nh q[2];\nh q[3];\nh q[4];\nh q[5];\nh q[6];\nh q[7];\nh q[8];\nh q[9];\n"
        "tdg q[0];\nt q[2];\ntdg q[4];\nt q[6];\ntdg q[8];\n"
        "h q[0];\nh q[2];\nh q[4];\nh q[6];\nh q[8];\n"
        "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\nmeasure q[2] -> c[2];\nmeasure q[3] -> c[3];\nmeasure q[4] -> c[4];\n"
        "measure q[5] -> c[5];\nmeasure q[6] -> c[6];\nmeasure q[7] -> c[7];\nmeasure q[8] -> c[8];\nmeasure q[9] -> c[9];\n";

    bool all_ok = true;
    all_ok &= check_qasm("five_t", five_t, 32, 0, PivotPolicy::Newest);
    all_ok &= check_qasm("five_t", five_t, 32, 0, PivotPolicy::Oldest);
    all_ok &= check_qasm("cs_ccz", cs_ccz, 32, 0, PivotPolicy::Newest);
    all_ok &= check_qasm("cs_ccz", cs_ccz, 32, 0, PivotPolicy::Oldest);
    all_ok &= check_qasm("w10", w10, 4, 0, PivotPolicy::Newest);
    all_ok &= check_qasm("w10", w10, 4, 0, PivotPolicy::Oldest);

    std::error_code ec;
    fs::remove_all(scratch, ec);
    return all_ok ? 0 : 1;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        int rc = run_self_test(MPI_COMM_WORLD, rank, size);
        MPI_Finalize();
        return rc;
    }
    if (argc < 2) {
        if (rank == 0) {
            std::cerr << "Usage:\n"
                      << "  mpirun -np 2^r " << argv[0] << " --self-test\n"
                      << "  mpirun -np 2^r " << argv[0] << " <circuit.qasm> [--shots N] [--seed S] [--reorder] [--pivot-policy newest|oldest]\n";
        }
        MPI_Finalize();
        return 1;
    }

    int shots = 1;
    unsigned seed = 7;
    int group_mode = 0;
    PivotPolicy pol = PivotPolicy::Newest;
    auto parse_pos = [&](const char* raw, const char* flag) -> long long {
        long long v = -1;
        const auto r = std::from_chars(raw, raw + std::strlen(raw), v);
        if (r.ec != std::errc{} || r.ptr != raw + std::strlen(raw)) {
            if (rank == 0) std::cerr << "Error: invalid integer for " << flag << ": '" << raw << "'\n";
            return -2;
        }
        return v;
    };
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--shots" && i + 1 < argc) {
            long long v = parse_pos(argv[++i], "--shots");
            if (v < 1) { if (rank == 0 && v != -2) std::cerr << "Error: --shots must be >= 1\n"; MPI_Finalize(); return 1; }
            shots = static_cast<int>(v);
        } else if (a == "--seed" && i + 1 < argc) {
            long long v = parse_pos(argv[++i], "--seed");
            if (v < 0) { if (rank == 0 && v != -2) std::cerr << "Error: --seed must be >= 0\n"; MPI_Finalize(); return 1; }
            seed = static_cast<unsigned>(v);
        } else if (a == "--reorder") group_mode = 4;
        else if (a == "--two-sided") group_mode = std::max(group_mode, 3);
        else if (a == "--pivot-policy" && i + 1 < argc) {
            std::string p = argv[++i];
            if (p == "oldest" || p == "fifo") pol = PivotPolicy::Oldest;
        }
    }

    if (size < 1 || (size & (size - 1)) != 0) {
        if (rank == 0) std::cerr << "Error: MPI rank count must be a power of 2 (got " << size << ")\n";
        MPI_Finalize();
        return 1;
    }

    // Ensure all ranks share an identical non-zero seed even when --seed 0 is passed.
    if (seed == 0 && rank == 0) {
        std::random_device rd;
        seed = rd();
        if (seed == 0) seed = 1u;
    }
    unsigned bcast_seed = seed;
    MPI_Bcast(&bcast_seed, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    seed = bcast_seed;

    namespace fs = std::filesystem;
    fs::path src(argv[1]);
    std::string qasm_bytes;
    int read_ok = 1;
    if (rank == 0) {
        std::ifstream fin(src);
        if (!fin) {
            std::cerr << "Error: cannot open input circuit: " << src.string() << "\n";
            read_ok = 0;
        } else {
            std::ostringstream ss;
            ss << fin.rdbuf();
            qasm_bytes = ss.str();
        }
    }
    MPI_Bcast(&read_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!read_ok) {
        MPI_Finalize();
        return 1;
    }
    unsigned long long qlen = qasm_bytes.size();
    MPI_Bcast(&qlen, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    if (rank != 0) qasm_bytes.resize(static_cast<size_t>(qlen));
    if (qlen > 0) MPI_Bcast(qasm_bytes.data(), static_cast<int>(qlen), MPI_CHAR, 0, MPI_COMM_WORLD);

    const std::string wd = "/tmp/pbc_mpi_run_" + std::to_string(getpid()) + "_r" + std::to_string(rank);
    int rc = 0;
    try {
        fs::create_directories(wd);
        {
            std::ofstream fout(fs::path(wd) / (src.stem().string() + ".qasm"));
            if (!fout) throw std::runtime_error("failed to stage circuit in " + wd);
            fout << qasm_bytes;
        }
        QuCirc::group_mode_default() = group_mode;
        pivot_policy_default() = pol;
        MpiStatevectorBackend mpi_be(MPI_COMM_WORLD);
        auto res = run_pbc_mbqc_prebuilt(wd + "/", src.stem().string(), "MSI", "Comp", "Res",
                                         shots, 0, false, -1, seed, 1, false, 20, SvMode::Compressed,
                                         nullptr, &mpi_be);
        mpi_be.report(std::cout);
        if (rank == 0) {
            std::cout << "Shots: " << shots << "  Seed: " << seed
                      << "  Wall: " << res.total_time_s
                      << " s  Peak live: " << mpi_be.peak_live() << "\nHistogram:\n";
            for (const auto& [outcome, count] : res.histogram) {
                std::cout << "  " << outcome << " : " << count << "\n";
            }
        }
    } catch (const std::exception& e) {
        if (rank == 0) std::cerr << "Error: " << e.what() << "\n";
        rc = 1;
    }

    std::error_code ec;
    fs::remove_all(wd, ec);
    MPI_Finalize();
    return rc;
}
