# Benchmarks and Reproducibility

Run commands from the repository root after building `build/pbc`, `build/bench_dp_fair`, and `build/demo_adapter`.

```sh
make -j4 pbc libpbc bench-dp-fair demo-adapter pbc-mps
make paper-check
python3 examples/large_sampling.py --timings > build/large.json
python3 examples/compare_memory.py > build/memory.json
python3 examples/compare_sampling.py > build/sampling.json
python3 examples/hybrid_sweep.py --seeds 7 17 37 --out build/hybrid.json
python3 benchmarks/run_software_paper_bench.py --out build/software-paper-bench.json
python3 benchmarks/run_release_benchmarks.py --section all --out-dir build/benchmarks
```

By default, every benchmark script writes under `build/` so archived datasets in [results/](../results/) are never overwritten unintentionally. Pass `--out-dir results` (or `--out results/...`) only when intentionally regenerating the tagged release archive.

## Release datasets (`results/`)

- `paper-cpu.json`, `memory-cpu.json`, `sampling-cpu.json`, `hybrid-cpu.json`, `large-sampling-cpu.json`, `large-timing-cpu.json`: CPU cross-checks between fused and reference paths (`examples/*.py`), storing arguments, input/binary SHA-256 digests, histograms, and counts.
- `software-paper-bench.json`: Controlled single-thread Task 1 ablation, Task 2 hybrid cap sweep, large-scale sampling / `--dummy` probes, and inter-step controller latency / lifetime profiles (`benchmarks/run_software_paper_bench.py`).
- `bench_latency_vs_t.json`: Inter-step classical controller latency across growing depth $d$ at fixed $n$ (where $W$ also grows with $d$).
- `bench_dp_fair.json`: Same-instance post-reduction exact bottleneck DP vs. beam-only, greedy-only, qubit-reuse-only, and combined `--reorder` (including multi-qubit blocks, partial-readout joint completion, and the 200-graph `gen_rankwidth_graph` stress suite).
- `bench_hardware_inspired.json`: Hardware-inspired benchmark profiles (IBM Eagle/Heron kicked Ising, Harvard–QuEra 48-logical-qubit hIQP, Google Sycamore 53q OTOC), including Task 1 `xyz` vs. `joint` widths, Task 2 live-cap estimates, exact laptop simulations across 8 continuous $\theta_h$ angles, and arbitrary-width Regime-B profiles via `wide_profiler.py`.
- `bench_sycamore_transition.json`: 10-seed Sycamore-inspired 53q OTOC transition ($N_D = 20 \dots 40$) with per-shot all-to-all and routed 2Q counts and single-clock hardware timing metrics.
- `bench_release_suite.json`: Reproducible multi-thread CPU scaling (5-repeat medians), $\ge 50$-shot pivot-policy Pareto tables with standard errors, 4-architecture routing overhead, `demo_adapter` 5-platform scorecards, 15-term TFIM-6 QWC batch estimation (`examples/tfim6.qasm`), hardware-aware virtualization (`--hw-virt`), and 50k-shot noisy Helios trajectory / blast-radius / REM checks against the exact 19-qubit statevector value.
- `bench_external_audit.json`: Live external-tool comparisons (`Qiskit Aer` and `Clifft` when installed, with explicit status categories).
- `bench_readout_only_m1.json`: Opt-in single-readout (`m=1`) Clifford+$T$ `--readout-only-m1` benchmarks head-to-head against standard Task 1 (`--reorder --complete-readouts joint`) and Task 2 `--cap` (`--adaptive --opt-sampling`, $\varepsilon=0.05$, $99\%$ confidence), recording $d_X$, width reductions, $\Lambda$, sample counts, `live_max`, `fair_dropped`, fallback status, wall times, and two-sample `z_score` checks (`--section readout_only_m1`).
- `bench_structured.json`, `bench_aqft_scaling.json`, `bench_continuous_boundaries.json`: Curated 14-fixture structured-circuit benchmarks (`examples/structured_checks.py`, Table 8), 20-row catalytic phase-gradient AQFT $(n,b)$ width-scaling sweep (Table 9), and continuous-angle RUS boundary sweeps for Willow-inspired 64q OTOC and Quantinuum-inspired 98q RCS (`--section boundaries`).

> **Provenance note:** The tracked `results/*.json` release snapshots were captured on the pre-consolidation commit `22b5d4a` (where the internal development version string was `1.1.0` prior to consolidating the debut public release as `v1.0.0`); the benchmarked core algorithms are unchanged and all tables in `docs/PBC-MinMem.pdf` match these archived snapshots directly.

## Published hardware-circuit generators (`benchmarks/hero/`)

Exact OpenQASM 2 circuit generators, mathematical verifiers, arbitrary-width destructive profiling tools, and historical benchmark snapshots live in [benchmarks/hero/](hero/README.md). Verify them self-contained with:

```sh
python3 benchmarks/hero/reproduce_hero.py --quick
```

## Hard-instance stress suite (`benchmarks/hard_suite/`)

Thirteen curated high-saturation OpenQASM 2.0 circuits spanning causal locking, pure-commuting matroids/graphs/hypergraphs, non-Clifford 2Q entanglers, algorithmic regimes, and single-readout (`m=1`) `--readout-only-m1` barriers live in [benchmarks/hard_suite/](hard_suite/README.md). Run Task 1 and Task 2 (`--cap`) checks via:

```sh
python3 benchmarks/hard_suite/run_hard_suite.py
```

## External Comparison Baselines (Not Bundled)

- **CompHybPBC (Peres & Galvão, *Quantum* 7, 1126, 2023):** `https://github.com/fcrperes/CompHybPBC`
- **PACTS (Peres et al., 2026):** `https://github.com/fcrperes/PACTS`
- **Qiskit Aer (`statevector`, `extended_stabilizer`, `matrix_product_state`):** `https://github.com/Qiskit/qiskit-aer` (v0.18.4)
- **Clifft:** `https://github.com/unitaryfoundation/clifft` (v0.15.0)
