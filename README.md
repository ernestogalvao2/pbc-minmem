# PBC-MinMem

By **Ernesto F. Galvão**

**Adaptive Pauli-based computation, hybrid estimation, and controller-latency profiling**

Repository: <https://github.com/ernestogalvao2/pbc-minmem> (Version `1.0.0`)

PBC-MinMem compiles a fixed quantum circuit into an adaptive sequence of classically controlled Pauli measurements. Use it for **Task 1** (exact sampling from the circuit's output distribution with qubit reuse), **Task 2** (hybrid estimation of an output probability or QWC-grouped multi-observable Hamiltonian under a live magic-qubit cap), or **controller latency, topology routing, qubit-lifetime, and MCMR blast-radius profiling** for HPC–QPU integration. The compiler, SIMD deferred-top compressed CPU simulator, C/Python API (`libpbc`), reference adapter, declarative hardware profiles, and profiling tools have zero external dependencies beyond a GCC/Clang C++17 compiler and Make.

## Self-contained documentation bundle

- **[Software paper & practical guide (`docs/PBC-MinMem.pdf`)](docs/PBC-MinMem.pdf)** — Version 1.0.0: PBC primer, public PBC software ecosystem, scratch-free Task 1 & Task 2 usage (with `CompactTableau`, guarded iterated `aux_free` pre-closure, opt-in `--readout-only-m1`, `--allow-rus-failure`, and synthetic-vs-physical provenance), post-reduction block-aware exact DP vs. `--reorder` benchmark (`31/32` standard curated + `197/200` $G(n,\tfrac{1}{2})$ random graph-state stress instances via `make bench-dp-fair`), SIMD/deferred-top multi-thread CPU scaling (5-repeat medians), lifetime–CNOT Pareto pivoting and explicit feedback depth, metric-closure Steiner-tree (KMB 2-approx) routing accounting across four preset architectures, hardware-inspired circuit benchmarks ([`benchmarks/hero/`](benchmarks/hero/)), closed-loop Eagle noisy trajectory & blast-radius findings, HPC–QPU integration with opt-in `backends/{mpi,gpu,mps}` plug-ins, and a live external-tool comparison appendix (`CompHybPBC`, `PACTS`, Qiskit Aer, and `Clifft`). Editable source: [docs/report/main.tex](docs/report/main.tex).
- **Companion theory paper** (*Reducing quantum memory in Pauli-based computation*, forthcoming on arXiv) — Derivations of the $\min(n+1, \lfloor t/2\rfloor+1, \lfloor(t+m)/3\rfloor+1)$ peak bound ($t>0$; single-readout $t/3$ slope), fixed-order optimality, optimal joint readout completion, symmetric native CS/CCZ decompositions and block-packing tradeoffs, adaptive hybrid estimation guarantees, single-readout $m=1$ boundaries, and hardware-inspired circuit benchmarks.

The C++ implementation builds on Filipa C. R. Peres's [CompHybPBC](https://github.com/fcrperes/CompHybPBC) and the [Peres–Galvão paper in *Quantum*](https://doi.org/10.22331/q-2023-10-03-1126), adding:

- Free-group reductions (default `--group-rank-cap 63`, incremental prefix/suffix GF(2) closure, and guarded iterated `aux_free` pre-closure with exact same-axis `T/T†` and continuous `rz(θ)` merging/$\pi/4$-snapping plus commuting same-span `CS/CS†/CCZ` Clifford pair collapse), early output-parity readouts, block-aware heuristic gate reordering (with `--target-width` / `--opt` slack control and $L_*$-scored partial-readout search for $K\le 160, n\le 128$), and native `--complete-readouts joint` optimal completion (default in Task 2 `--cap`).
- Cost-guarded Task 1 pre-compilation portfolio (`--prepass [auto|off|ssa|resynth|full]`, default `auto` with `--free-groups`/`--two-sided`/`--reorder` and in the C/Python API): combines Clean-Ancilla SSA splitting (fine and coarse variants) with iterated Pauli-frame subspace pre-closure and $\mathbb{Z}_8$ phase-polynomial re-synthesis (cubic-radical compression, collective-parity clique factorization, and time-budgeted TODD) behind a two-stage strict no-regression cost guard. Unlocks $W = O(\log(n/\varepsilon))$ live memory on catalytic phase-gradient AQFT, constant-width execution on non-local Clifford encodings, and strong algebraic compression on structured QROM, LCU/QSVT, MSD, Hidden-Shift, and uniform all-to-all `CS` cost layers (`examples/structured/`).
- Opt-in single-readout (`m=1`) Clifford+T readout-only compiler and exact sampler (`--readout-only-m1`, `--ro-max-states N`, default `200000`, plus Task 2 `--ro-force-sample`) for both **Task 1** and **Task 2 `--cap`**: operates on the `c_aux`-faithful post-`--free-groups` stream with exact `n -> d_X` CNOT/SWAP spectator compression, affine-quadratic refutation (`L1`/`L1b`/`L1c`), exact `k=0`/fair-coin detection, capped two-pass adjoint second-moment pair/discard detection (`L2_fast`), peeled sparse adjoint Fourier extraction for exact dyadic `W_sim <= 1` (`stoch_k0`), non-adaptive `W_sim <= 2` (`mix2`), exact zero-LP greedy `SWITCH`+`TRI` block packing (`block_mix2`), and shallow depth-`<= 2` adaptive splitting (`adapt_block2`, zero quasiprobability overhead), plus a commuting pair-span compression + JIT Bell + adaptive $Q_k^\perp$ fallback. In Task 2 `--cap`, whenever the sparse Fourier spectrum finishes without capping, `--readout-only-m1` returns the exact normalized $\mathbb{Z}[\sqrt{2}]/2^D$ triple $(A+B\sqrt{2})/2^D$ and $p_1$ directly with `0` shots and `0` live qubits (`method: "exact_fourier"`, completing all 14/14 rows of `results/bench_readout_only_m1.json`, including `--cap 1` Sycamore instances); passing `--ro-force-sample` bypasses the analytic shortcut to benchmark the compiled RO quantum/tree sampler (`L1c`/`L2_fast` pre-discards, `FAIR_DROP` / RO adaptive-tree leaf stopping, and a strict no-regression fallback guard to standard `--cap`, e.g. `examples/paper/mixed_synth.qasm`: `W: 4 -> 2` in Task 1 and `Λ: 3.414 -> 1.000`, `703` shots at `--cap 2`).
- Factorized $O((q_{\mathrm{count}}+b_{\max})^2)$ online inverse Clifford tableau (`CompactTableau`, with lazy wire activation, lowest-free-column packing, and dynamic wide `--dummy` support beyond 64 live slots) yielding flat sub-microsecond inter-step controller latency on default Task 1 runs (`--mbqc` is now the Task 1 default; `--legacy-string` opts into the pre-MBQC fallback).
- Native CS and CCZ resources (with the companion paper's symmetric diagonal-Clifford channel decompositions), continuous-angle RUS `rz`/`p`/`u1` gates, full `qelib1.inc` gate expansions (`id`, `x`, `y`, `z`, `sdg`, `sx`, `sxdg`, `cz`, `cy`, `swap`, `rx`, `ry`, `u`/`u2`/`u3`, `rzz`, `rxx`, `ryy`) plus native multi-qubit Pauli rotations `rpauli(theta, "[+-]P...")`, opt-in exact bitmask DP reordering (`--reorder-exact-k N`, default `0`), compiled schedule IR export (`--export-schedule FILE`), and an auto-selected SIMD (NEON / AVX2+FMA / GCC-Clang scalar), cache-blocked, deferred-top compressed CPU statevector with dynamic chunked shot scheduling.
- Live-memory-capped Task 2 with adaptive trees, optimal importance sampling, QWC-grouped multi-observable batching (`--observables`, shipped example `examples/observables_tfim6.txt`), hardware-aware virtualization (`--hw-virt`, `--over-cap`), and `--max-v` up to `48` (`60` internally).
- 63-qubit `LiveBackend` masks, lifetime–CNOT Pareto pivot policies (`newest`, `oldest`, `deadline`, `weighted`, `lookahead`, `hw-aware`), explicit feedback depth, unified single-clock `--hw-report` scorecards, four preset profiles (`profiles/`) with KMB 2-approx Steiner-tree routing accounting (`--target-arch`, `--hw-profile`), and modular opt-in `--noisy-backend` / `--blast-radius` diagnostics.
- Lock-free, ABI-versioned (`struct_size`) C ABI (`libpbc`, [`src/pbc_c_api.h`](src/pbc_c_api.h)) with C callback `LiveBackend` (`PbcLiveBackendCallbacks`) and compile-once / run-many handles (`PbcCompiledCircuit`), a zero-dependency Python wrapper (`pip install .` via `pyproject.toml` or [`python/pbc_minmem.py`](python/pbc_minmem.py)), and separate opt-in simulation plug-ins under [`backends/mpi/`](backends/mpi/), [`backends/gpu/`](backends/gpu/), and [`backends/mps/`](backends/mps/).
- **Opt-in multi-round coherent-QEC classical simulation extensions:** Zero-regression classical simulation modes inside `CompactTableau` leaving all hardware-compilation and Task 2 paths unchanged:
  - `--sim-direct-rz`: exact deterministic unitary Pauli rotation injection for `rz(theta)`, `t`, and `tdg` directly on the compressed live statevector (eliminates 20-rung RUS ladders, zero RUS error, drops peak live width by 1 qubit on surface and QLDPC codes).
  - `--sv-fp32`: single-precision `std::complex<float>` live statevector kernels (`2×` lower RAM, raises single-node live cap to `W <= 30`).
  - Native mid-circuit `reset q[a];` in OpenQASM 2.0: in-place ancilla retirement and `|0>` re-initialization in `CompactTableau` ($O(1)$ wires and $O(R)$ compile time across arbitrary QEC rounds $R$).
  - Zero-width per-shot stochastic Pauli noise (`x_err(p)`, `y_err(p)`, `z_err(p)`, `depol1(p)`, `pauli_noise(px,py,pz)`) flipped directly on inverse-tableau signs, plus `--out-b8 <file.b8>` Stim-compatible bit-packed shot output for `PyMatching` / `ldpc`.

## Try it in three minutes

Build with a C++17 compiler and Make from this directory. Pass a `.qasm` path directly (intermediates are staged automatically in a cleaned temp directory; legacy `<dir> <circuit>` mode is also supported).

```sh
make -j4 pbc libpbc
./build/pbc --task1 examples/interference.qasm --reorder --shots 1024 --seed 7 --reference-backend
./build/pbc --task2 tests/cap/e2e_ising6x3.qasm --cap 2 --adaptive --opt-sampling \
  --precision 0.05 --confidence 0.99 --threads 1 --seed 7 --reference-backend
python3 python/pbc_minmem.py   # optional C/Python ctypes wrapper self-test
```

The first command returns a two-bit histogram (keys listed left-to-right in `measure`-statement order). The second estimates a single probability `0.4008` (exact `0.3923`, 15 distinct compiled circuits, 3,826 samples, at most two live magic qubits). Remove `--reference-backend` for the fast SIMD compressed CPU simulator.

## Profile controller latency, lifetimes, routing, and large-scale structure

```sh
# 1. Pure in-shot classical latency, qubit dwell times, and 5-platform scorecard (<=63 live qubits)
./build/pbc --task1 examples/large/tfim1d_100_3.qasm --reorder --shots 10 --seed 7 \
  --null-backend --profile-latency --hw-report --pivot-policy weighted --age-weight 2.0 \
  --trace-shot build/shot0.jsonl --json build/summary.json

# 2. Steiner-tree (KMB 2-approx) routing accounting with exact 4-pass parity fan-in
./build/pbc --task1 examples/large/tfim2d_8x8_2.qasm --reorder --shots 10 --seed 7 \
  --target-arch sc-heavyhex --null-backend --profile-latency --json build/routed.json

# 3. Structural scaling probe on arbitrarily wide circuits (dummy-outcome simulation)
./build/pbc --task1 examples/large/tfim1d_100_3.qasm --reorder --dummy --shots 10 --seed 7 --json build/dummy.json

# 4. Run the minimal LiveBackend hardware-budget example
make demo-adapter
./build/demo_adapter examples/large/ tfim1d_100_3 --pivot-policy oldest
```

## Optional HPC and experimental backends

The core `pbc` binary stays strictly exact and zero-dependency. Three optional `LiveBackend` plug-ins live under `backends/`:

- **`backends/mpi/` (exact distributed CPU):** `make pbc-mpi && make test_mpi_backend` (requires OpenMPI/MPICH; verified exact on 2 and 4 ranks).
- **`backends/gpu/` (untested CUDA GPU source sketch):** header syntax verified via `make check-gpu-headers` (build on CUDA nodes via `make -C backends/gpu`; not yet validated on physical GPU hardware in this CPU-only release).
- **`backends/mps/` (experimental online compressed-window MPS prototype):** `make pbc-mps && make test_mps_backend`.

## Verify everything

```sh
make -j4 test                 # 42 core C++, CLI, prepass, C ABI, and MPS regression suites
make bench-dp-fair            # build post-reduction block-aware exact DP vs. reorder binary
make test_mpi_backend         # optional: distributed MPI exactness test (np=2, 4)
python3 python/pbc_minmem.py  # C ABI + Python ctypes wrapper self-test
make paper-check              # 9 sampling schedules and 4 capped estimates (Python 3.10+)
make structured-check         # 14 curated structured-circuit fixtures in examples/structured/
```

## Choose a starting point

| Goal | Material |
| --- | --- |
| PBC primer, benchmarks, routing & latency guide | [Software paper](docs/PBC-MinMem.pdf) and [LaTeX](docs/report/main.tex) |
| Theoretical bounds & proofs | Companion theory paper (forthcoming on arXiv) |
| Run circuits, `--prepass`, `--complete-readouts joint`, `--readout-only-m1`, `--pivot-policy`, `--batch-readout`, `--observables`, `--json` | [User guide](docs/usage.md) and [option reference](docs/cli.md) |
| Curated structured algorithms (AQFT, Hubbard, Steane, QROM, LCU/QSVT, MSD, IQP/QAOA, HSC) | [`examples/structured/`](examples/structured/README.md) and `make structured-check` |
| Implement a QPU adapter, routing profile, or noisy diagnostic | [Device contract](docs/backend.md), [C++ interface](src/live_backend.h), [`profiles/`](profiles/), and [adapter demo](examples/custom_backend_demo.cpp) |
| Run batch jobs, MPI, CUDA, and site evaluations on HPC | [HPC guide](docs/hpc.md), [`backends/`](backends/), and [Slurm example](examples/run-array.sh) |
| Reproduce CPU and baseline benchmarks | [Benchmark instructions](benchmarks/README.md) and [results](results/) |
| Verify implementation | `make -j4 test`, `make paper-check`, and [additional numerical checks](verification/README.md) |

## Before using results

A live register counts simultaneous logical magic qubits. A physical layout may also require state factories, reset, and error correction (use `--target-arch` / `--hw-profile` to include simplified coupling-graph Steiner routing). CPU simulator timings exclude QPU and queue time; use `--profile-latency` to isolate pure classical controller compute latency. The cap estimator's tolerance covers ideal sampling uncertainty; physical hardware requires a separate noise analysis (`--noisy-backend` and `--blast-radius` provide simplified trajectory diagnostics rather than a full device digital twin).

## License and Acknowledgements

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream `CompHybPBC` attribution and [CITATION.cff](CITATION.cff) for citation metadata.

This software was developed at the International Iberian Nanotechnology Laboratory (INL) within the framework of the **EuroQHPC-Integration (EuroQHPC-I)** project (EuroQCS-Spain consortium), which is supported by the European High-Performance Computing Joint Undertaking (EuroHPC JU) and the Digital Europe Programme under Grant Agreement No. 101159808, as well as by participating national funding authorities. We acknowledge the EuroQCS-Spain consortium—led by the Barcelona Supercomputing Center (BSC-CNS) in partnership with the Institut de Física d'Altes Energies (IFAE) and INL—for collaboration and access to the MareNostrum Ona quantum computing partition integrated with the MareNostrum 5 supercomputer.
