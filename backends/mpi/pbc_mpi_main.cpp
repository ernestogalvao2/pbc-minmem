// pbc_mpi_main.cpp — MPI distributed Task 1 runner & self-test for PBC-MinMem.

#include "mpi_live_backend.h"
#include "pbc_compiler.h"
#include "reference_backend.h"

#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>

static int run_self_test(MPI_Comm comm, int rank, int size) {
    namespace fs = std::filesystem;
    int root_pid = (rank == 0) ? static_cast<int>(getpid()) : 0;
    MPI_Bcast(&root_pid, 1, MPI_INT, 0, comm);
    const std::string scratch = "/tmp/pbc_mpi_selftest_" + std::to_string(root_pid);
    if (rank == 0) fs::create_directories(scratch);
    MPI_Barrier(comm);

    auto check_qasm = [&](const char* name, const char* qasm, int shots, int group_mode, PivotPolicy pol) -> bool {
        if (rank == 0) {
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

    if (rank == 0) {
        std::error_code ec;
        fs::remove_all(scratch, ec);
    }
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
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--shots" && i + 1 < argc) shots = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<unsigned>(std::atoi(argv[++i]));
        else if (a == "--reorder") group_mode = 4;
        else if (a == "--two-sided") group_mode = std::max(group_mode, 3);
        else if (a == "--pivot-policy" && i + 1 < argc) {
            std::string p = argv[++i];
            if (p == "oldest" || p == "fifo") pol = PivotPolicy::Oldest;
        }
    }

    namespace fs = std::filesystem;
    fs::path src(argv[1]);
    int root_pid = (rank == 0) ? static_cast<int>(getpid()) : 0;
    MPI_Bcast(&root_pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    std::string wd = "/tmp/pbc_mpi_run_" + std::to_string(root_pid);
    if (rank == 0) {
        fs::create_directories(wd);
        fs::copy_file(src, fs::path(wd) / src.filename(), fs::copy_options::overwrite_existing);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    try {
        QuCirc::group_mode_default() = group_mode;
        pivot_policy_default() = pol;
        MpiStatevectorBackend mpi_be(MPI_COMM_WORLD);
        auto res = run_pbc_mbqc_prebuilt(wd + "/", src.stem().string(), "MSI", "Comp", "Res",
                                         shots, 0, false, -1, seed, 1, false, 20, SvMode::Compressed,
                                         nullptr, &mpi_be);
        mpi_be.report(std::cout);
        if (rank == 0) {
            std::cout << "Shots: " << shots << "  Wall: " << res.total_time_s
                      << " s  Peak live: " << mpi_be.peak_live() << "\n";
        }
    } catch (const std::exception& e) {
        if (rank == 0) std::cerr << "Error: " << e.what() << "\n";
        if (rank == 0) { std::error_code ec; fs::remove_all(wd, ec); }
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) { std::error_code ec; fs::remove_all(wd, ec); }
    MPI_Finalize();
    return 0;
}
