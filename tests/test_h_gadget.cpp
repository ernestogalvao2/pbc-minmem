// test_h_gadget.cpp — unit and integration tests for H-gate gadgetization.

#include "../src/h_gadget.h"

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

static int tests_passed = 0;
static int tests_run = 0;

#define TEST(name) do { ++tests_run; std::cout << "  " << name << "... "; } while(0)
#define PASS() do { ++tests_passed; std::cout << "OK" << std::endl; } while(0)

static bool sw(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

static int count_gates(const std::vector<std::string>& circ,
                       const std::string& prefix) {
    int n = 0;
    for (const auto& line : circ)
        if (sw(line, prefix)) ++n;
    return n;
}

// =====================================================================
// Clifford simplification tests
// =====================================================================

static void test_simplify_section() {
    std::cout << "\n--- Clifford H-simplification ---\n";

    TEST("No H gates -> no change");
    {
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "cx q_stab[0],q_stab[1];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(result.num_ancillas == 0);
        assert(result.circuit_list.size() == circ.size());
    }
    PASS();

    TEST("H-H cancellation on same qubit");
    {
        // h q0; t q0; h q0; h q0; t q0 -> the two adjacent H's cancel
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        // After H-H cancellation, there are no internal H gates left.
        assert(result.num_ancillas == 0);
        // The circuit should have no H gates.
        assert(count_gates(result.circuit_list, "h ") == 0);
    }
    PASS();

    TEST("H-H cancellation with intervening gate on different qubit");
    {
        // h q0; t q1; h q0 -> H's cancel (t q1 doesn't touch q0)
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "t q_stab[1];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(result.num_ancillas == 0);
        assert(count_gates(result.circuit_list, "h ") == 0);
    }
    PASS();

    TEST("H-X-H -> Z reduction (sandwich)");
    {
        // t q0; h q0; x q0; h q0; t q0 -> t q0; z q0; t q0
        // H·X·H = Z, so both H gates are eliminated.
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "x q_stab[0];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        // H·X·H = Z, so the simplification produces H·(X)·H -> Z.
        // But the actual rule is H·X = Z·H (commutation), which then
        // allows H·H cancellation. Either way, no H gates remain.
        assert(count_gates(result.circuit_list, "h ") == 0);
        assert(result.num_ancillas == 0);
    }
    PASS();

    TEST("H-Z-H -> X reduction via H·Z = X·H commutation");
    {
        // t q0; h q0; z q0; h q0; t q0 -> t q0; x q0; t q0
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "z q_stab[0];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(count_gates(result.circuit_list, "h ") == 0);
        assert(result.num_ancillas == 0);
    }
    PASS();

    TEST("H·S·S·H = H·Z·H = X reduction");
    {
        // t q0; h q0; s q0; s q0; h q0; t q0 -> t q0; x q0; t q0
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "s q_stab[0];\n",
            "s q_stab[0];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(count_gates(result.circuit_list, "h ") == 0);
        assert(result.num_ancillas == 0);
        // Should contain an x gate from the reduction.
        assert(count_gates(result.circuit_list, "x ") == 1);
    }
    PASS();
}

// =====================================================================
// Gadgetization core tests
// =====================================================================

static void test_gadgetize_section() {
    std::cout << "\n--- Gadgetization core ---\n";

    TEST("No internal H gates -> no ancillas");
    {
        // H gates only at boundaries (before first T, after last T).
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "cx q_stab[0],q_stab[1];\n",
            "t q_stab[1];\n",
            "h q_stab[1];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(result.num_ancillas == 0);
        assert(result.expanded_q_count == 2);
    }
    PASS();

    TEST("Single internal H -> 1 ancilla + CX");
    {
        // t q0; h q0; t q0 -> internal H between two T gates
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(result.num_ancillas == 1);
        assert(result.expanded_q_count == 3);
        assert(result.deferred.size() == 1);
        assert(result.deferred[0].consumed_qubit == 0);
        assert(result.deferred[0].ancilla_qubit == 2);

        // The CX should be present: cx q_stab[2],q_stab[0] (ancilla controls)
        assert(count_gates(result.circuit_list, "cx ") >= 1);
        // One H gate remains: the ancilla preparation H (boundary, not internal).
        assert(count_gates(result.circuit_list, "h ") == 1);
        // The T gate after the H should now reference qubit 2 (remapped).
        // Find the second T gate.
        int t_count = 0;
        for (const auto& line : result.circuit_list) {
            if (sw(line, "t ")) {
                ++t_count;
                if (t_count == 2) {
                    // Should reference q_stab[2] (the ancilla).
                    assert(line.find("q_stab[2]") != std::string::npos);
                }
            }
        }
        assert(t_count == 2);
        // qreg should be expanded.
        for (const auto& line : result.circuit_list) {
            if (sw(line, "qreg q_stab[")) {
                assert(line.find("[3]") != std::string::npos);
                break;
            }
        }
    }
    PASS();

    TEST("Multiple internal H gates -> chained remapping");
    {
        // t q0; h q0; t q0; h q0; t q0
        // Two internal H gates: first remaps q0->q2, second remaps q0->q3
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(result.num_ancillas == 2);
        assert(result.expanded_q_count == 4);
        assert(result.deferred.size() == 2);
        // First gadget: consumed q0, ancilla q2
        assert(result.deferred[0].consumed_qubit == 0);
        assert(result.deferred[0].ancilla_qubit == 2);
        // Second gadget: consumed q2 (remapped q0), ancilla q3
        assert(result.deferred[1].consumed_qubit == 2);
        assert(result.deferred[1].ancilla_qubit == 3);
        // Two ancilla H gates (boundary preparation).
        assert(count_gates(result.circuit_list, "h ") == 2);
    }
    PASS();

    TEST("H on different qubits -> independent ancillas");
    {
        // t q0; h q0; h q1; t q0; t q1
        // Both H's are internal (between first T at index 0 and last T).
        // But h q1 is only internal if there's a T on q1 before it.
        // Let's ensure both are internal:
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "t q_stab[1];\n",
            "h q_stab[0];\n",
            "h q_stab[1];\n",
            "t q_stab[0];\n",
            "t q_stab[1];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(result.num_ancillas == 2);
        assert(result.expanded_q_count == 4);
        // Two ancilla H gates (one per gadgetized H).
        assert(count_gates(result.circuit_list, "h ") == 2);
    }
    PASS();
}

// =====================================================================
// Z-correction propagation tests
// =====================================================================

static void test_correction_section() {
    std::cout << "\n--- Z-correction propagation ---\n";

    TEST("Z correction stays on ancilla through T/S gates");
    {
        // t q0; h q0; t q0; s q0 -> after gadgetizing, Z correction on ancilla q2
        // T and S are diagonal, Z commutes through them, correction stays on q2.
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "s q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(result.num_ancillas == 1);
        // Correction should be on ancilla qubit 2 only (bit 0 of gadget 0).
        assert(result.corr_matrix[2][0] == 1);
        // No correction on other qubits.
        assert(result.corr_matrix[0][0] == 0);
        assert(result.corr_matrix[1][0] == 0);
    }
    PASS();

    TEST("Z on CX target propagates to control");
    {
        // t q0; h q0; cx q1,q0; t q0
        // After gadgetizing H on q0: ancilla q2 has Z correction.
        // Then cx q1,q2 (remapped): Z on target (q2) propagates to control (q1).
        // Final: corr[q1] has bit 0 set, corr[q2] has bit 0 set.
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "cx q_stab[1],q_stab[0];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(result.num_ancillas == 1);
        // Z on CX target (q2) propagates to control (q1).
        assert((result.corr_matrix[1][0] & 1) == 1);
        assert((result.corr_matrix[2][0] & 1) == 1);
    }
    PASS();

    TEST("Z on CX control does not propagate");
    {
        // t q0; h q0; cx q0,q1; t q0
        // After gadgetizing: ancilla q2 has Z correction.
        // Then cx q2,q1 (remapped): Z on control (q2) stays on control only.
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "cx q_stab[0],q_stab[1];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto result = gadgetize_internal_h(circ, 2);
        assert(result.num_ancillas == 1);
        // Z on control (q2) doesn't propagate to target (q1).
        assert((result.corr_matrix[1][0] & 1) == 0);
        assert((result.corr_matrix[2][0] & 1) == 1);
    }
    PASS();
}

// =====================================================================
// insert_h_gadget_measurements tests
// =====================================================================

static void test_insertion_section() {
    std::cout << "\n--- Deferred measurement insertion ---\n";

    TEST("No ancillas -> no-op");
    {
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        HGadgetResult hg;
        hg.num_ancillas = 0;
        auto orig = circ;
        insert_h_gadget_measurements(circ, hg);
        assert(circ == orig);
    }
    PASS();

    TEST("Single deferred measurement inserted before original measure");
    {
        // Simulate a gadgetized circuit with 1 deferred H-gadget.
        std::vector<std::string> circ = {
            "qreg q_stab[3];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "cx q_stab[0],q_stab[2];\n",
            "t q_stab[2];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        HGadgetResult hg;
        hg.num_ancillas = 1;
        hg.expanded_q_count = 3;
        hg.deferred = {{0, 2}};
        hg.corr_matrix = {{0}, {0}, {1}};  // Z correction on qubit 2 from gadget 0

        insert_h_gadget_measurements(circ, hg);

        // Should have c_hgadget creg.
        assert(count_gates(circ, "creg c_hgadget") == 1);
        // Should have a measure for the consumed qubit.
        bool found_hg_measure = false;
        for (const auto& line : circ) {
            if (line.find("c_hgadget[0]") != std::string::npos &&
                sw(line, "measure ")) {
                found_hg_measure = true;
            }
        }
        assert(found_hg_measure);
        // Should have conditional S gates (Z = S^2) for the correction.
        int cond_s_count = 0;
        for (const auto& line : circ) {
            if (line.find("if(c_hgadget[0]==1) s") != std::string::npos)
                ++cond_s_count;
        }
        assert(cond_s_count == 2);  // Z = S^2
    }
    PASS();

    TEST("Deferred measurements appear before original measurements");
    {
        std::vector<std::string> circ = {
            "qreg q_stab[3];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "cx q_stab[0],q_stab[2];\n",
            "t q_stab[2];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        HGadgetResult hg;
        hg.num_ancillas = 1;
        hg.expanded_q_count = 3;
        hg.deferred = {{0, 2}};
        hg.corr_matrix = {{0}, {0}, {1}};

        insert_h_gadget_measurements(circ, hg);

        // Find positions of h-gadget measure and original measure.
        int hg_pos = -1, orig_pos = -1;
        for (int i = 0; i < static_cast<int>(circ.size()); ++i) {
            if (circ[i].find("c_hgadget") != std::string::npos &&
                sw(circ[i], "measure "))
                hg_pos = i;
            if (circ[i].find("c_stab") != std::string::npos &&
                sw(circ[i], "measure "))
                orig_pos = i;
        }
        assert(hg_pos >= 0 && orig_pos >= 0);
        assert(hg_pos < orig_pos);
    }
    PASS();
}

// =====================================================================
// Integration: gadgetize + insert
// =====================================================================

static void test_integration_section() {
    std::cout << "\n--- Integration (end-to-end) ---\n";

    TEST("Full pipeline: gadgetize + insert on simple circuit");
    {
        // t q0; h q0; t q0; measure q0
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto hg = gadgetize_internal_h(circ, 2);
        auto result = hg.circuit_list;
        insert_h_gadget_measurements(result, hg);

        // Should have expanded qreg.
        for (const auto& line : result) {
            if (sw(line, "qreg q_stab[")) {
                assert(line.find("[3]") != std::string::npos);
                break;
            }
        }
        // Should have c_hgadget creg.
        assert(count_gates(result, "creg c_hgadget") == 1);
        // One H gate remains (ancilla preparation).
        assert(count_gates(result, "h ") == 1);
        // Should have CX from gadgetization.
        assert(count_gates(result, "cx ") >= 1);
        // Should have deferred measurement.
        bool has_hg_meas = false;
        for (const auto& line : result)
            if (line.find("c_hgadget") != std::string::npos && sw(line, "measure "))
                has_hg_meas = true;
        assert(has_hg_meas);
    }
    PASS();

    TEST("Circuit with no internal H -> unchanged through pipeline");
    {
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "h q_stab[0];\n",
            "t q_stab[0];\n",
            "cx q_stab[0],q_stab[1];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto hg = gadgetize_internal_h(circ, 2);
        auto result = hg.circuit_list;
        insert_h_gadget_measurements(result, hg);

        // No ancillas, so circuit should be essentially unchanged.
        assert(hg.num_ancillas == 0);
        assert(result.size() == circ.size());
    }
    PASS();

    TEST("Correction on multiple qubits after CX propagation");
    {
        // t q0; h q0; cx q1,q0; t q0; measure q0
        // Z correction starts on ancilla (q2), propagates to q1 through CX target.
        std::vector<std::string> circ = {
            "qreg q_stab[2];\n",
            "creg c_stab[1];\n",
            "t q_stab[0];\n",
            "h q_stab[0];\n",
            "cx q_stab[1],q_stab[0];\n",
            "t q_stab[0];\n",
            "measure q_stab[0] -> c_stab[0];\n",
        };
        auto hg = gadgetize_internal_h(circ, 2);
        auto result = hg.circuit_list;
        insert_h_gadget_measurements(result, hg);

        // Should have conditional S on both q1 and q2.
        int cond_s_q1 = 0, cond_s_q2 = 0;
        for (const auto& line : result) {
            if (line.find("if(c_hgadget[0]==1) s q_stab[1]") != std::string::npos)
                ++cond_s_q1;
            if (line.find("if(c_hgadget[0]==1) s q_stab[2]") != std::string::npos)
                ++cond_s_q2;
        }
        assert(cond_s_q1 == 2);  // Z = S^2 on q1
        assert(cond_s_q2 == 2);  // Z = S^2 on q2
    }
    PASS();
}

// =====================================================================
// main
// =====================================================================

int main() {
    std::cout << "=== H-Gadget Tests ===" << std::endl;

    test_simplify_section();
    test_gadgetize_section();
    test_correction_section();
    test_insertion_section();
    test_integration_section();

    std::cout << "\n" << tests_passed << "/" << tests_run
              << " tests passed." << std::endl;

    return (tests_passed == tests_run) ? 0 : 1;
}
