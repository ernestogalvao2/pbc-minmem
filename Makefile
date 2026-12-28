CXX      ?= g++
CXXFLAGS := -std=c++17 -Wall -Wextra -O2 -pthread

SRCDIR   := src
TESTDIR  := tests
BUILDDIR := build

SRCS     := $(SRCDIR)/pauli_operator.cpp $(SRCDIR)/qasm_parser.cpp $(SRCDIR)/pbc_compiler.cpp $(SRCDIR)/statevector.cpp $(SRCDIR)/t_opt.cpp $(SRCDIR)/onewqc.cpp $(SRCDIR)/phase_poly.cpp $(SRCDIR)/h_gadget.cpp $(SRCDIR)/clifford_tableau.cpp $(SRCDIR)/compact_tableau.cpp $(SRCDIR)/mbqc_pattern.cpp $(SRCDIR)/graph_state.cpp $(SRCDIR)/gadgets.cpp $(SRCDIR)/hybrid_decomp.cpp $(SRCDIR)/hybrid_decomp_table.cpp $(SRCDIR)/nf_tree.cpp $(SRCDIR)/rot_reduce.cpp $(SRCDIR)/circuit_prepass.cpp $(SRCDIR)/readout_only_m1.cpp $(SRCDIR)/hybrid_cap.cpp
OBJS     := $(BUILDDIR)/pauli_operator.o $(BUILDDIR)/qasm_parser.o $(BUILDDIR)/pbc_compiler.o $(BUILDDIR)/statevector.o $(BUILDDIR)/t_opt.o $(BUILDDIR)/onewqc.o $(BUILDDIR)/phase_poly.o $(BUILDDIR)/h_gadget.o $(BUILDDIR)/clifford_tableau.o $(BUILDDIR)/compact_tableau.o $(BUILDDIR)/mbqc_pattern.o $(BUILDDIR)/graph_state.o $(BUILDDIR)/gadgets.o $(BUILDDIR)/hybrid_decomp.o $(BUILDDIR)/hybrid_decomp_table.o $(BUILDDIR)/nf_tree.o $(BUILDDIR)/rot_reduce.o $(BUILDDIR)/circuit_prepass.o $(BUILDDIR)/readout_only_m1.o $(BUILDDIR)/hybrid_cap.o
GRAPH_PBC_OBJ  := $(BUILDDIR)/graph_pbc.o
LC_OPT_OBJ     := $(BUILDDIR)/lc_optimizer.o
# Any header change rebuilds all objects (headers include each other).
HEADERS        := $(wildcard $(SRCDIR)/*.h)

TEST_PAULI_SRC := $(TESTDIR)/test_pauli.cpp
TEST_PAULI_BIN := $(BUILDDIR)/test_pauli

TEST_QASM_SRC  := $(TESTDIR)/test_qasm.cpp
TEST_QASM_BIN  := $(BUILDDIR)/test_qasm

TEST_COMP_SRC  := $(TESTDIR)/test_compiler.cpp
TEST_COMP_BIN  := $(BUILDDIR)/test_compiler

TEST_SV_SRC    := $(TESTDIR)/test_statevector.cpp
TEST_SV_BIN    := $(BUILDDIR)/test_statevector

TEST_HYB_SRC   := $(TESTDIR)/test_hybrid.cpp
TEST_HYB_BIN   := $(BUILDDIR)/test_hybrid

BENCH_SRC      := $(TESTDIR)/benchmark.cpp
BENCH_BIN      := $(BUILDDIR)/benchmark

BENCH_SV_SRC   := $(TESTDIR)/bench_statevector.cpp
BENCH_SV_BIN   := $(BUILDDIR)/bench_statevector

TEST_TOPT_SRC  := $(TESTDIR)/test_t_opt.cpp
TEST_TOPT_BIN  := $(BUILDDIR)/test_t_opt

TEST_STAT_SRC  := $(TESTDIR)/test_pbc_statistical.cpp
TEST_STAT_BIN  := $(BUILDDIR)/test_pbc_statistical

TEST_THR_SRC   := $(TESTDIR)/test_threading.cpp
TEST_THR_BIN   := $(BUILDDIR)/test_threading

TEST_1WQC_SRC  := $(TESTDIR)/test_onewqc.cpp
TEST_1WQC_BIN  := $(BUILDDIR)/test_onewqc

TEST_CT_SRC    := $(TESTDIR)/test_clifford_tableau.cpp
TEST_CT_BIN    := $(BUILDDIR)/test_clifford_tableau

TEST_MP_SRC    := $(TESTDIR)/test_mbqc_pattern.cpp
TEST_MP_BIN    := $(BUILDDIR)/test_mbqc_pattern

TEST_MC_SRC    := $(TESTDIR)/test_mbqc_compiler.cpp
TEST_MC_BIN    := $(BUILDDIR)/test_mbqc_compiler

TEST_GS_SRC    := $(TESTDIR)/test_graph_state.cpp
TEST_GS_BIN    := $(BUILDDIR)/test_graph_state

TEST_MS_SRC    := $(TESTDIR)/test_mbqc_statistical.cpp
TEST_MS_BIN    := $(BUILDDIR)/test_mbqc_statistical

TEST_HM_SRC    := $(TESTDIR)/test_hybrid_mbqc.cpp
TEST_HM_BIN    := $(BUILDDIR)/test_hybrid_mbqc

BENCH_MBQC_SRC := $(TESTDIR)/bench_mbqc.cpp
BENCH_MBQC_BIN := $(BUILDDIR)/bench_mbqc
BENCH_MAGIC_SRC := $(TESTDIR)/bench_magic.cpp
BENCH_MAGIC_BIN := $(BUILDDIR)/bench_magic

TEST_GAD_SRC   := $(TESTDIR)/test_gadgets.cpp
TEST_GAD_BIN   := $(BUILDDIR)/test_gadgets

TEST_MG_SRC    := $(TESTDIR)/test_magic_gadgets.cpp
TEST_HMAG_SRC  := $(TESTDIR)/test_hybrid_magic.cpp
TEST_HMAG_BIN  := $(BUILDDIR)/test_hybrid_magic
TEST_MG_BIN    := $(BUILDDIR)/test_magic_gadgets
TEST_RUS_SRC   := $(TESTDIR)/test_rus.cpp
TEST_RUS_BIN   := $(BUILDDIR)/test_rus
TEST_NF_SRC    := $(TESTDIR)/test_nf_tree.cpp
TEST_NF_BIN    := $(BUILDDIR)/test_nf_tree
TEST_CAP_SRC   := $(TESTDIR)/test_hybrid_cap.cpp
TEST_CAP_BIN   := $(BUILDDIR)/test_hybrid_cap
# Regression tests and command-line tests
TEST_REV_SRC   := $(TESTDIR)/test_review_fixes.cpp
TEST_REV_BIN   := $(BUILDDIR)/test_review_fixes
TEST_ITER_SRC  := $(TESTDIR)/test_iter_free_merge.cpp
TEST_ITER_BIN  := $(BUILDDIR)/test_iter_free_merge
TEST_RO_SRC    := $(TESTDIR)/test_readout_only_m1.cpp
TEST_RO_BIN    := $(BUILDDIR)/test_readout_only_m1
TEST_T2RO_SRC  := $(TESTDIR)/test_task2_ro_m1.cpp
TEST_T2RO_BIN  := $(BUILDDIR)/test_task2_ro_m1
TEST_PRE_SRC   := $(TESTDIR)/test_circuit_prepass.cpp
TEST_PRE_BIN   := $(BUILDDIR)/test_circuit_prepass

MAIN_SRC       := $(SRCDIR)/main.cpp
MAIN_BIN       := $(BUILDDIR)/pbc

.PHONY: all pbc test test_compact_tableau test_coherent_qec_ext test_v1_features test_review_fixes test_iter_free_merge test_circuit_prepass test_readout_only_m1 test_task2_ro_m1 test_cli test_hybrid_cap test_nf_tree test_gadgets test_magic_gadgets test_rus test_hybrid_magic test_pauli test_qasm test_compiler test_statevector test_hybrid test_t_opt test_phase_poly test_h_gadget test_statistical test_threading test_onewqc test_clifford_tableau test_mbqc_pattern test_mbqc_compiler test_graph_state test_mbqc_statistical test_hybrid_mbqc test_lc test_live_backend test_latency_and_pivot test_session1 test_session2 test_session3 test_session4 test_session5 test_session6 test_regression bench bench_sv bench_hybrid_vq bench_1wqc bench_greedy bench_structured bench_per_shot bench_greedy_order bench_t_opt bench_phase_poly bench_h_gadget bench_mbqc bench_magic bench-dp-fair demo-adapter libpbc diag_theorem1 diag_anticomm test_graph_pbc bench_graph_pbc bench_large_pipeline bench_nullspace bench_nullspace_micro bench_rho diag_lc bench_lc_weight diag_rungs paper-check structured-check pbc-mpi test_mpi_backend pbc-mps test_mps_backend check-gpu-headers clean

all: pbc test

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(BUILDDIR)/pauli_operator.o: $(SRCDIR)/pauli_operator.cpp $(SRCDIR)/pauli_operator.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/hybrid_decomp.o: $(SRCDIR)/hybrid_decomp.cpp | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/hybrid_decomp_table.o: $(SRCDIR)/hybrid_decomp_table.cpp | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/gadgets.o: $(SRCDIR)/gadgets.cpp $(SRCDIR)/gadgets.h $(SRCDIR)/statevector.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/nf_tree.o: $(SRCDIR)/nf_tree.cpp $(SRCDIR)/nf_tree.h $(SRCDIR)/qasm_parser.h $(SRCDIR)/pauli_operator.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/rot_reduce.o: $(SRCDIR)/rot_reduce.cpp $(SRCDIR)/rot_reduce.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/circuit_prepass.o: $(SRCDIR)/circuit_prepass.cpp $(SRCDIR)/circuit_prepass.h $(SRCDIR)/rot_reduce.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/readout_only_m1.o: $(SRCDIR)/readout_only_m1.cpp $(SRCDIR)/readout_only_m1.h $(SRCDIR)/qasm_parser.h $(SRCDIR)/rot_reduce.h $(SRCDIR)/t_opt.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_RO_BIN): $(TEST_RO_SRC) $(HEADERS) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@

test_readout_only_m1: $(TEST_RO_BIN)
	./$(TEST_RO_BIN)

$(TEST_T2RO_BIN): $(TEST_T2RO_SRC) $(HEADERS) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@

test_task2_ro_m1: $(TEST_T2RO_BIN)
	./$(TEST_T2RO_BIN)

$(TEST_PRE_BIN): $(TEST_PRE_SRC) $(HEADERS) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@

test_circuit_prepass: $(TEST_PRE_BIN)
	./$(TEST_PRE_BIN)

# Task 2 with live-register cap (--cap)
$(BUILDDIR)/hybrid_cap.o: $(SRCDIR)/hybrid_cap.cpp $(HEADERS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/qasm_parser.o: $(SRCDIR)/qasm_parser.cpp $(SRCDIR)/qasm_parser.h $(SRCDIR)/rot_reduce.h $(SRCDIR)/circuit_prepass.h $(SRCDIR)/nf_tree.h $(SRCDIR)/gadgets.h $(SRCDIR)/t_opt.h $(SRCDIR)/h_gadget.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/h_gadget.o: $(SRCDIR)/h_gadget.cpp $(SRCDIR)/h_gadget.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/t_opt.o: $(SRCDIR)/t_opt.cpp $(SRCDIR)/t_opt.h $(SRCDIR)/phase_poly.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/phase_poly.o: $(SRCDIR)/phase_poly.cpp $(SRCDIR)/phase_poly.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/statevector.o: $(SRCDIR)/statevector.cpp $(SRCDIR)/statevector.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/onewqc.o: $(SRCDIR)/onewqc.cpp $(SRCDIR)/onewqc.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/clifford_tableau.o: $(SRCDIR)/clifford_tableau.cpp $(SRCDIR)/clifford_tableau.h $(SRCDIR)/pauli_operator.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/compact_tableau.o: $(SRCDIR)/compact_tableau.cpp $(SRCDIR)/compact_tableau.h $(HEADERS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/mbqc_pattern.o: $(SRCDIR)/mbqc_pattern.cpp $(SRCDIR)/mbqc_pattern.h $(SRCDIR)/qasm_parser.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/graph_state.o: $(SRCDIR)/graph_state.cpp $(SRCDIR)/graph_state.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/pbc_compiler.o: $(SRCDIR)/pbc_compiler.cpp $(SRCDIR)/pbc_compiler.h $(SRCDIR)/pauli_operator.h $(SRCDIR)/qasm_parser.h $(SRCDIR)/statevector.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Note: onewqc, h_gadget, graph_state, and lc_optimizer remain as legacy C++ API modules
# covered by unit tests (test_onewqc, test_h_gadget, test_graph_state, test_lc);
# lc_optimizer is not linked into the main CLI binary (where --lc is rejected).
$(MAIN_BIN): $(MAIN_SRC) $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(MAIN_SRC) $(OBJS) $(GRAPH_PBC_OBJ) -o $@

pbc: $(MAIN_BIN)

$(TEST_PAULI_BIN): $(TEST_PAULI_SRC) $(BUILDDIR)/pauli_operator.o | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_PAULI_SRC) $(BUILDDIR)/pauli_operator.o -o $@

$(TEST_QASM_BIN): $(TEST_QASM_SRC) $(BUILDDIR)/pauli_operator.o $(BUILDDIR)/qasm_parser.o $(BUILDDIR)/t_opt.o $(BUILDDIR)/phase_poly.o $(BUILDDIR)/h_gadget.o $(BUILDDIR)/gadgets.o $(BUILDDIR)/statevector.o $(BUILDDIR)/hybrid_decomp.o $(BUILDDIR)/hybrid_decomp_table.o $(BUILDDIR)/nf_tree.o $(BUILDDIR)/rot_reduce.o $(BUILDDIR)/circuit_prepass.o | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_QASM_SRC) $(BUILDDIR)/pauli_operator.o $(BUILDDIR)/qasm_parser.o $(BUILDDIR)/t_opt.o $(BUILDDIR)/phase_poly.o $(BUILDDIR)/h_gadget.o $(BUILDDIR)/gadgets.o $(BUILDDIR)/statevector.o $(BUILDDIR)/hybrid_decomp.o $(BUILDDIR)/hybrid_decomp_table.o $(BUILDDIR)/nf_tree.o $(BUILDDIR)/rot_reduce.o $(BUILDDIR)/circuit_prepass.o -o $@

$(TEST_COMP_BIN): $(TEST_COMP_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_COMP_SRC) $(OBJS) -o $@

$(TEST_SV_BIN): $(TEST_SV_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_SV_SRC) $(OBJS) -o $@

$(TEST_HYB_BIN): $(TEST_HYB_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_HYB_SRC) $(OBJS) -o $@

test_pauli: $(TEST_PAULI_BIN)
	./$(TEST_PAULI_BIN)

test_qasm: $(TEST_QASM_BIN)
	./$(TEST_QASM_BIN)

test_compiler: $(TEST_COMP_BIN)
	./$(TEST_COMP_BIN)

test_statevector: $(TEST_SV_BIN)
	./$(TEST_SV_BIN)

test_hybrid: $(TEST_HYB_BIN)
	./$(TEST_HYB_BIN)

test: test_compact_tableau test_coherent_qec_ext test_v1_features test_review_fixes test_iter_free_merge test_circuit_prepass test_readout_only_m1 test_task2_ro_m1 test_cli test_hybrid_cap test_nf_tree test_gadgets test_magic_gadgets test_rus test_hybrid_magic test_pauli test_qasm test_compiler test_statevector test_hybrid test_t_opt test_phase_poly test_statistical test_threading test_onewqc test_clifford_tableau test_mbqc_pattern test_mbqc_compiler test_graph_state test_mbqc_statistical test_hybrid_mbqc test_lc test_live_backend test_latency_and_pivot test_session1 test_session2 test_session3 test_session4 test_session5 test_session6 test_regression test_mps_backend

test_compact_tableau: $(BUILDDIR)/test_compact_tableau
	./$(BUILDDIR)/test_compact_tableau

$(BUILDDIR)/test_compact_tableau: $(TESTDIR)/test_compact_tableau.cpp $(HEADERS) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@

test_coherent_qec_ext: $(BUILDDIR)/test_coherent_qec_ext
	./$(BUILDDIR)/test_coherent_qec_ext

$(BUILDDIR)/test_coherent_qec_ext: $(TESTDIR)/test_coherent_qec_ext.cpp $(HEADERS) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@

test_v1_features: $(BUILDDIR)/test_v1_features
	./$(BUILDDIR)/test_v1_features

$(BUILDDIR)/test_v1_features: $(TESTDIR)/test_v1_features.cpp $(SRCDIR)/pbc_c_api.cpp $(HEADERS) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TESTDIR)/test_v1_features.cpp $(SRCDIR)/pbc_c_api.cpp $(OBJS) -o $@

$(TEST_TOPT_BIN): $(TEST_TOPT_SRC) $(BUILDDIR)/t_opt.o $(BUILDDIR)/phase_poly.o | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_TOPT_SRC) $(BUILDDIR)/t_opt.o $(BUILDDIR)/phase_poly.o -o $@

test_t_opt: $(TEST_TOPT_BIN)
	./$(TEST_TOPT_BIN)

TEST_PP_SRC    := $(TESTDIR)/test_phase_poly.cpp
TEST_PP_BIN    := $(BUILDDIR)/test_phase_poly

$(TEST_PP_BIN): $(TEST_PP_SRC) $(BUILDDIR)/phase_poly.o | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_PP_SRC) $(BUILDDIR)/phase_poly.o -o $@

test_phase_poly: $(TEST_PP_BIN)
	./$(TEST_PP_BIN)

TEST_HG_SRC    := $(TESTDIR)/test_h_gadget.cpp
TEST_HG_BIN    := $(BUILDDIR)/test_h_gadget

$(TEST_HG_BIN): $(TEST_HG_SRC) $(BUILDDIR)/h_gadget.o $(BUILDDIR)/phase_poly.o $(BUILDDIR)/t_opt.o $(BUILDDIR)/qasm_parser.o $(BUILDDIR)/pauli_operator.o $(BUILDDIR)/statevector.o $(BUILDDIR)/gadgets.o $(BUILDDIR)/hybrid_decomp.o $(BUILDDIR)/hybrid_decomp_table.o $(BUILDDIR)/nf_tree.o $(BUILDDIR)/rot_reduce.o $(BUILDDIR)/circuit_prepass.o | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_HG_SRC) $(BUILDDIR)/h_gadget.o $(BUILDDIR)/phase_poly.o $(BUILDDIR)/t_opt.o $(BUILDDIR)/qasm_parser.o $(BUILDDIR)/pauli_operator.o $(BUILDDIR)/statevector.o $(BUILDDIR)/gadgets.o $(BUILDDIR)/hybrid_decomp.o $(BUILDDIR)/hybrid_decomp_table.o $(BUILDDIR)/nf_tree.o $(BUILDDIR)/rot_reduce.o $(BUILDDIR)/circuit_prepass.o -o $@

test_h_gadget: $(TEST_HG_BIN)
	./$(TEST_HG_BIN)

$(TEST_STAT_BIN): $(TEST_STAT_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_STAT_SRC) $(OBJS) -o $@

test_statistical: $(TEST_STAT_BIN)
	./$(TEST_STAT_BIN)

$(TEST_THR_BIN): $(TEST_THR_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_THR_SRC) $(OBJS) -o $@

test_threading: $(TEST_THR_BIN)
	./$(TEST_THR_BIN)

$(TEST_1WQC_BIN): $(TEST_1WQC_SRC) $(OBJS) $(GRAPH_PBC_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_1WQC_SRC) $(OBJS) $(GRAPH_PBC_OBJ) -o $@

test_onewqc: $(TEST_1WQC_BIN)
	./$(TEST_1WQC_BIN)

$(TEST_CT_BIN): $(TEST_CT_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_CT_SRC) $(OBJS) -o $@

test_clifford_tableau: $(TEST_CT_BIN)
	./$(TEST_CT_BIN)

$(TEST_MP_BIN): $(TEST_MP_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_MP_SRC) $(OBJS) -o $@

test_mbqc_pattern: $(TEST_MP_BIN)
	./$(TEST_MP_BIN)

$(TEST_GAD_BIN): $(TEST_GAD_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_GAD_SRC) $(OBJS) -o $@

test_gadgets: $(TEST_GAD_BIN)
	./$(TEST_GAD_BIN)

$(TEST_MG_BIN): $(TEST_MG_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_MG_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_magic_gadgets: $(TEST_MG_BIN)
	./$(TEST_MG_BIN)

# Repeat-until-success rotations and normal-form tree tests
$(TEST_NF_BIN): $(TEST_NF_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_NF_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_nf_tree: $(TEST_NF_BIN)
	./$(TEST_NF_BIN)

$(TEST_ITER_BIN): $(TEST_ITER_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_ITER_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_iter_free_merge: $(TEST_ITER_BIN)
	./$(TEST_ITER_BIN)

$(TEST_RUS_BIN): $(TEST_RUS_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_RUS_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_rus: $(TEST_RUS_BIN)
	./$(TEST_RUS_BIN)

$(TEST_CAP_BIN): $(TEST_CAP_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_CAP_SRC) $(OBJS) -o $@

test_hybrid_cap: $(TEST_CAP_BIN)
	./$(TEST_CAP_BIN)

test_review_fixes: $(TEST_REV_BIN)
	./$(TEST_REV_BIN)

$(TEST_REV_BIN): $(TEST_REV_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_REV_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

# command-line behaviour of build/pbc (flag order, guards, messages): tests/test_cli.sh
test_cli: $(MAIN_BIN)
	bash $(TESTDIR)/test_cli.sh $(MAIN_BIN)

$(TEST_HMAG_BIN): $(TEST_HMAG_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_HMAG_SRC) $(OBJS) -o $@

test_hybrid_magic: $(TEST_HMAG_BIN)
	./$(TEST_HMAG_BIN)

$(TEST_MC_BIN): $(TEST_MC_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_MC_SRC) $(OBJS) -o $@

test_mbqc_compiler: $(TEST_MC_BIN)
	./$(TEST_MC_BIN)

$(TEST_GS_BIN): $(TEST_GS_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_GS_SRC) $(OBJS) -o $@

test_graph_state: $(TEST_GS_BIN)
	./$(TEST_GS_BIN)

$(TEST_MS_BIN): $(TEST_MS_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_MS_SRC) $(OBJS) -o $@

test_mbqc_statistical: $(TEST_MS_BIN)
	./$(TEST_MS_BIN)

$(TEST_HM_BIN): $(TEST_HM_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_HM_SRC) $(OBJS) -o $@

test_hybrid_mbqc: $(TEST_HM_BIN)
	./$(TEST_HM_BIN)

$(BENCH_MBQC_BIN): $(BENCH_MBQC_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_MBQC_SRC) $(OBJS) -o $@

bench_mbqc: $(BENCH_MBQC_BIN)
	./$(BENCH_MBQC_BIN)

# Standalone benchmark binary; driven by circuits/gen/run_bench.py
$(BENCH_MAGIC_BIN): $(BENCH_MAGIC_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_MAGIC_SRC) $(OBJS) -o $@

bench_magic: $(BENCH_MAGIC_BIN)

$(BENCH_BIN): $(BENCH_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_SRC) $(OBJS) -o $@

bench: $(BENCH_BIN)
	cd $(dir $(BENCH_BIN)) && ./benchmark

$(BENCH_SV_BIN): $(BENCH_SV_SRC) $(BUILDDIR)/statevector.o | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_SV_SRC) $(BUILDDIR)/statevector.o -o $@

bench_sv: $(BENCH_SV_BIN)
	./$(BENCH_SV_BIN)

BENCH_HVQ_SRC  := $(TESTDIR)/bench_hybrid_vq.cpp
BENCH_HVQ_BIN  := $(BUILDDIR)/bench_hybrid_vq

$(BENCH_HVQ_BIN): $(BENCH_HVQ_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_HVQ_SRC) $(OBJS) -o $@

bench_hybrid_vq: $(BENCH_HVQ_BIN)
	./$(BENCH_HVQ_BIN)

BENCH_1WQC_SRC := $(TESTDIR)/bench_1wqc.cpp
BENCH_1WQC_BIN := $(BUILDDIR)/bench_1wqc

$(BENCH_1WQC_BIN): $(BENCH_1WQC_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_1WQC_SRC) $(OBJS) -o $@

bench_1wqc: $(BENCH_1WQC_BIN)
	cd $(dir $(BENCH_1WQC_BIN)) && ./bench_1wqc

BENCH_GREEDY_SRC := $(TESTDIR)/bench_greedy.cpp
BENCH_GREEDY_BIN := $(BUILDDIR)/bench_greedy

$(BENCH_GREEDY_BIN): $(BENCH_GREEDY_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_GREEDY_SRC) $(OBJS) -o $@

bench_greedy: $(BENCH_GREEDY_BIN)
	./$(BENCH_GREEDY_BIN)

BENCH_STRUCT_SRC := $(TESTDIR)/bench_structured.cpp
BENCH_STRUCT_BIN := $(BUILDDIR)/bench_structured

$(BENCH_STRUCT_BIN): $(BENCH_STRUCT_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_STRUCT_SRC) $(OBJS) -o $@

bench_structured: $(BENCH_STRUCT_BIN)
	./$(BENCH_STRUCT_BIN)

BENCH_PSHOT_SRC := $(TESTDIR)/bench_per_shot.cpp
BENCH_PSHOT_BIN := $(BUILDDIR)/bench_per_shot

$(BENCH_PSHOT_BIN): $(BENCH_PSHOT_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_PSHOT_SRC) $(OBJS) -o $@

bench_per_shot: $(BENCH_PSHOT_BIN)
	./$(BENCH_PSHOT_BIN)

BENCH_GORDER_SRC := $(TESTDIR)/bench_greedy_order.cpp
BENCH_GORDER_BIN := $(BUILDDIR)/bench_greedy_order

$(BENCH_GORDER_BIN): $(BENCH_GORDER_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_GORDER_SRC) $(OBJS) -o $@

bench_greedy_order: $(BENCH_GORDER_BIN)
	./$(BENCH_GORDER_BIN)

BENCH_TOPT_SRC := $(TESTDIR)/bench_t_opt.cpp
BENCH_TOPT_BIN := $(BUILDDIR)/bench_t_opt

$(BENCH_TOPT_BIN): $(BENCH_TOPT_SRC) $(BUILDDIR)/t_opt.o $(BUILDDIR)/phase_poly.o | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_TOPT_SRC) $(BUILDDIR)/t_opt.o $(BUILDDIR)/phase_poly.o -o $@

bench_t_opt: $(BENCH_TOPT_BIN)
	./$(BENCH_TOPT_BIN)

BENCH_PP_SRC := $(TESTDIR)/bench_phase_poly.cpp
BENCH_PP_BIN := $(BUILDDIR)/bench_phase_poly

$(BENCH_PP_BIN): $(BENCH_PP_SRC) $(BUILDDIR)/t_opt.o $(BUILDDIR)/phase_poly.o | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_PP_SRC) $(BUILDDIR)/t_opt.o $(BUILDDIR)/phase_poly.o -o $@

bench_phase_poly: $(BENCH_PP_BIN)
	./$(BENCH_PP_BIN)

BENCH_HG_SRC := $(TESTDIR)/bench_h_gadget.cpp
BENCH_HG_BIN := $(BUILDDIR)/bench_h_gadget

$(BENCH_HG_BIN): $(BENCH_HG_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_HG_SRC) $(OBJS) -o $@

bench_h_gadget: $(BENCH_HG_BIN)
	./$(BENCH_HG_BIN)

DIAG_T1_SRC    := $(TESTDIR)/diag_theorem1.cpp
DIAG_T1_BIN    := $(BUILDDIR)/diag_theorem1

$(DIAG_T1_BIN): $(DIAG_T1_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(DIAG_T1_SRC) $(OBJS) -o $@

diag_theorem1: $(DIAG_T1_BIN)
	./$(DIAG_T1_BIN)

DIAG_AC_SRC := $(TESTDIR)/diag_anticomm.cpp
DIAG_AC_BIN := $(BUILDDIR)/diag_anticomm

$(DIAG_AC_BIN): $(DIAG_AC_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(DIAG_AC_SRC) $(OBJS) -o $@

diag_anticomm: $(DIAG_AC_BIN)
	./$(DIAG_AC_BIN)

# Diagnostic check of RUS rung counts
DIAG_RUNGS_SRC := $(TESTDIR)/diag_rungs.cpp
DIAG_RUNGS_BIN := $(BUILDDIR)/diag_rungs

$(DIAG_RUNGS_BIN): $(DIAG_RUNGS_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(DIAG_RUNGS_SRC) $(OBJS) -o $@

diag_rungs: $(DIAG_RUNGS_BIN)
	./$(DIAG_RUNGS_BIN)

TEST_GP_SRC    := $(TESTDIR)/test_graph_pbc.cpp
TEST_GP_BIN    := $(BUILDDIR)/test_graph_pbc

$(GRAPH_PBC_OBJ): $(SRCDIR)/graph_pbc.cpp $(SRCDIR)/graph_pbc.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_GP_BIN): $(TEST_GP_SRC) $(OBJS) $(GRAPH_PBC_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_GP_SRC) $(OBJS) $(GRAPH_PBC_OBJ) -o $@

test_graph_pbc: $(TEST_GP_BIN)
	./$(TEST_GP_BIN)

BENCH_GP_SRC  := $(TESTDIR)/bench_graph_pbc.cpp
BENCH_GP_BIN  := $(BUILDDIR)/bench_graph_pbc

$(BENCH_GP_BIN): $(BENCH_GP_SRC) $(OBJS) $(GRAPH_PBC_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_GP_SRC) $(OBJS) $(GRAPH_PBC_OBJ) -o $@

bench_graph_pbc: $(BENCH_GP_BIN)
	./$(BENCH_GP_BIN)

BENCH_RHO_SRC := $(TESTDIR)/bench_rho.cpp
BENCH_RHO_BIN := $(BUILDDIR)/bench_rho

$(BENCH_RHO_BIN): $(BENCH_RHO_SRC) $(OBJS) $(GRAPH_PBC_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_RHO_SRC) $(OBJS) $(GRAPH_PBC_OBJ) -o $@

bench_rho: $(BENCH_RHO_BIN)
	./$(BENCH_RHO_BIN)

DIAG_LC_SRC := $(TESTDIR)/diag_lc.cpp
DIAG_LC_BIN := $(BUILDDIR)/diag_lc

$(DIAG_LC_BIN): $(DIAG_LC_SRC) $(OBJS) $(GRAPH_PBC_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(DIAG_LC_SRC) $(OBJS) $(GRAPH_PBC_OBJ) -o $@

diag_lc: $(DIAG_LC_BIN)
	./$(DIAG_LC_BIN)


$(LC_OPT_OBJ): $(SRCDIR)/lc_optimizer.cpp $(SRCDIR)/lc_optimizer.h $(SRCDIR)/graph_state.h $(SRCDIR)/graph_pbc.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

TEST_LC_SRC := $(TESTDIR)/test_lc.cpp
TEST_LC_BIN := $(BUILDDIR)/test_lc

$(TEST_LC_BIN): $(TEST_LC_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TEST_LC_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_lc: $(TEST_LC_BIN)
	./$(TEST_LC_BIN)

BENCH_LP_SRC  := $(TESTDIR)/bench_large_pipeline.cpp
BENCH_LP_BIN  := $(BUILDDIR)/bench_large_pipeline

$(BENCH_LP_BIN): $(BENCH_LP_SRC) $(OBJS) $(GRAPH_PBC_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_LP_SRC) $(OBJS) $(GRAPH_PBC_OBJ) -o $@

bench_large_pipeline: $(BENCH_LP_BIN)
	./$(BENCH_LP_BIN)

BENCH_NS_SRC  := $(TESTDIR)/bench_nullspace.cpp
BENCH_NS_BIN  := $(BUILDDIR)/bench_nullspace

$(BENCH_NS_BIN): $(BENCH_NS_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_NS_SRC) $(OBJS) -o $@

BENCH_LCW_SRC := $(TESTDIR)/bench_lc_weight.cpp
BENCH_LCW_BIN := $(BUILDDIR)/bench_lc_weight

$(BENCH_LCW_BIN): $(BENCH_LCW_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_LCW_SRC) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

bench_lc_weight: $(BENCH_LCW_BIN)
	./$(BENCH_LCW_BIN)

bench_nullspace: $(BENCH_NS_BIN)
	./$(BENCH_NS_BIN)

BENCH_NSM_SRC := $(TESTDIR)/bench_nullspace_micro.cpp
BENCH_NSM_BIN := $(BUILDDIR)/bench_nullspace_micro

$(BENCH_NSM_BIN): $(BENCH_NSM_SRC) $(OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(BENCH_NSM_SRC) $(OBJS) -o $@

bench_nullspace_micro: $(BENCH_NSM_BIN)
	./$(BENCH_NSM_BIN)

clean:
	rm -rf $(BUILDDIR)

$(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ): $(HEADERS)

test_live_backend: $(BUILDDIR)/test_live_backend
	./$(BUILDDIR)/test_live_backend

$(BUILDDIR)/test_live_backend: $(TESTDIR)/test_live_backend.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_latency_and_pivot: $(BUILDDIR)/test_latency_and_pivot
	./$(BUILDDIR)/test_latency_and_pivot

$(BUILDDIR)/test_latency_and_pivot: $(TESTDIR)/test_latency_and_pivot.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

demo-adapter: $(BUILDDIR)/demo_adapter

$(BUILDDIR)/demo_adapter: examples/custom_backend_demo.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

bench-dp-fair: $(BUILDDIR)/bench_dp_fair

$(BUILDDIR)/bench_dp_fair: benchmarks/bench_dp_fair.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $< $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

# Shared library for C ABI and Python ctypes wrapper (zero external deps).
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  LIBPBC_EXT   := dylib
  LIBPBC_FLAGS := -dynamiclib -install_name @rpath/libpbc_minmem.dylib
else
  LIBPBC_EXT   := so
  LIBPBC_FLAGS := -shared -Wl,-soname,libpbc_minmem.so
endif
PICDIR := $(BUILDDIR)/pic
LIBPBC_BIN := $(BUILDDIR)/libpbc_minmem.$(LIBPBC_EXT)
LIBPBC_SRCS := $(SRCS) $(SRCDIR)/graph_pbc.cpp $(SRCDIR)/lc_optimizer.cpp $(SRCDIR)/pbc_c_api.cpp
LIBPBC_OBJS := $(patsubst $(SRCDIR)/%.cpp,$(PICDIR)/%.o,$(LIBPBC_SRCS))

$(PICDIR):
	mkdir -p $(PICDIR)

$(PICDIR)/%.o: $(SRCDIR)/%.cpp $(HEADERS) | $(PICDIR)
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

$(LIBPBC_BIN): $(LIBPBC_OBJS) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(LIBPBC_FLAGS) $(LIBPBC_OBJS) -o $@

libpbc: $(LIBPBC_BIN)

test_session1: $(BUILDDIR)/test_session1
	./$(BUILDDIR)/test_session1

$(BUILDDIR)/test_session1: $(TESTDIR)/test_session1.cpp $(SRCDIR)/pbc_c_api.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TESTDIR)/test_session1.cpp $(SRCDIR)/pbc_c_api.cpp $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_session6: $(BUILDDIR)/test_session6
	./$(BUILDDIR)/test_session6

$(BUILDDIR)/test_session6: $(TESTDIR)/test_session6.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TESTDIR)/test_session6.cpp $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_session2: $(BUILDDIR)/test_session2
	./$(BUILDDIR)/test_session2

$(BUILDDIR)/test_session2: $(TESTDIR)/test_session2.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TESTDIR)/test_session2.cpp $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_session3: $(BUILDDIR)/test_session3
	./$(BUILDDIR)/test_session3

$(BUILDDIR)/test_session3: $(TESTDIR)/test_session3.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TESTDIR)/test_session3.cpp $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_session4: $(BUILDDIR)/test_session4
	./$(BUILDDIR)/test_session4

$(BUILDDIR)/test_session4: $(TESTDIR)/test_session4.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TESTDIR)/test_session4.cpp $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_session5: $(BUILDDIR)/test_session5
	./$(BUILDDIR)/test_session5

$(BUILDDIR)/test_session5: $(TESTDIR)/test_session5.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TESTDIR)/test_session5.cpp $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_regression: $(BUILDDIR)/test_regression $(MAIN_BIN) $(BUILDDIR)/bench_dp_fair $(LIBPBC_BIN)
	./$(BUILDDIR)/test_regression

$(BUILDDIR)/test_regression: $(TESTDIR)/test_regression.cpp $(SRCDIR)/pbc_c_api.cpp $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(TESTDIR)/test_regression.cpp $(SRCDIR)/pbc_c_api.cpp $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

# End-to-end checks for the shared examples in the manuscripts.
MPICXX ?= mpicxx
MPIRUN ?= mpirun

pbc-mpi: $(BUILDDIR)/pbc_mpi

$(BUILDDIR)/pbc_mpi: backends/mpi/pbc_mpi_main.cpp backends/mpi/mpi_live_backend.h $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(MPICXX) $(CXXFLAGS) -I$(SRCDIR) -Ibackends/mpi backends/mpi/pbc_mpi_main.cpp $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_mpi_backend: $(BUILDDIR)/pbc_mpi
	$(MPIRUN) -np 2 ./$(BUILDDIR)/pbc_mpi --self-test
	$(MPIRUN) -np 4 ./$(BUILDDIR)/pbc_mpi --self-test

pbc-mps: $(BUILDDIR)/pbc_mps

$(BUILDDIR)/pbc_mps: backends/mps/pbc_mps_main.cpp backends/mps/mps_backend.h $(HEADERS) $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -I$(SRCDIR) -Ibackends/mps backends/mps/pbc_mps_main.cpp $(OBJS) $(GRAPH_PBC_OBJ) $(LC_OPT_OBJ) -o $@

test_mps_backend: $(BUILDDIR)/pbc_mps
	./$(BUILDDIR)/pbc_mps --self-test

check-gpu-headers:
	printf '#include "cuda_live_backend.h"\n' | $(CXX) $(CXXFLAGS) -I$(SRCDIR) -Ibackends/gpu -fsyntax-only -x c++ -

paper-check: $(MAIN_BIN)
	python3 -B examples/paper_checks.py > $(BUILDDIR)/paper.json.tmp
	mv $(BUILDDIR)/paper.json.tmp $(BUILDDIR)/paper.json
	@python3 -c 'import json; d=json.load(open("$(BUILDDIR)/paper.json")); n_s=sum(1 for r in d["runs"] if "histogram" in r); n_e=sum(1 for r in d["runs"] if "estimate" in r); print(f"Verified {n_s} sampling schedules and {n_e} capped estimates in $(BUILDDIR)/paper.json")'

structured-check: $(MAIN_BIN)
	python3 -B examples/structured_checks.py > $(BUILDDIR)/structured.json.tmp
	mv $(BUILDDIR)/structured.json.tmp $(BUILDDIR)/structured.json
	@python3 -c 'import json; d=json.load(open("$(BUILDDIR)/structured.json")); rows=d["fixtures"]; n_p=sum(1 for r in rows if r["physical_shots"]>0); print(f"Verified {len(rows)} structured fixtures ({n_p} with physical sampling) in $(BUILDDIR)/structured.json")'
