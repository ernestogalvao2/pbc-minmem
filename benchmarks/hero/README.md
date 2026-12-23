# Published Hardware-Circuit Benchmarks (`benchmarks/hero/`)

Self-contained OpenQASM 2 circuit generators, exact mathematical verifiers, arbitrary-width destructive profiler, and historical JSON snapshots backing the hardware-inspired benchmarks in `docs/PBC-MinMem.pdf` and the companion theory paper.

## Quick verification (~15 s, Python 3.10+ and NumPy)

From the repository root after building `build/pbc`:

```sh
make -j4 pbc
python3 benchmarks/hero/reproduce_hero.py --quick
```

This verifies:
1. Exact unitaries and Clifford-point stabilizers for **IBM 127q Eagle / 156q Heron kicked Ising** ($O_{10}$, $O_{17}$), **Harvard–QuEra 48-logical-qubit hypercube IQP**, and **Google 53q Sycamore OTOC** (`generators/verify_generators.py`).
2. Exact 2-$T$ synthesis of $\sqrt{\mathrm{iSWAP}}$, Willow $\mathrm{iSWAP}$-like($\varphi=0.35$), Quantinuum Helios $R_{ZZ}(\pi/2)$, and `PBC-MinMem` native continuous-angle RUS ladders (`generators/verify_synthesis.py`).
3. Arbitrary-width (`W_peak > 31`) destructive profiling cross-checked against C++ `NullBackend` (`tools/wide_profiler.py --validate`).
4. Live exact Born-rule sampling smoke tests (100 shots each) on IBM Eagle $O_{17}$ ($W_{\mathrm{peak}}=10$ under `--complete-readouts joint`) and Google Sycamore 53q OTOC ($K=20, N_D=24$, `seed=2028`: $W=5$ joint, $W=10$ xyz; $K=18, N_D=50$, `seed=2021`: $W=9$ joint).

## Release benchmark suite (`results/bench_*.json`)

The primary v1.0.0 release datasets live under `results/` and are regenerated cleanly into `build/benchmarks/` (or `results/` with `--out-dir results`) by:

```sh
python3 benchmarks/run_release_benchmarks.py --section all
```

- `results/bench_latency_vs_t.json`: Inter-step controller latency across growing depth $d$ and $t_{\mathrm{out}}$ on 1D and 2D Ising families (note $W_{\mathrm{peak}}$ also grows with $d$).
- `results/bench_dp_fair.json`: Fair post-reduction exact DP vs. beam-only, greedy-only, qubit-reuse-only, and combined `--reorder` on identical event DAGs (plus the 200-graph `gen_rankwidth_graph` stress suite).
- `results/bench_hardware_inspired.json`: Hardware-inspired Task 1 `xyz` vs. `joint` widths, Task 2 `--cap` estimates, exact laptop simulations, and `wide_profiler.py` Regime-B profiles.
- `results/bench_sycamore_transition.json`: 10-seed Sycamore-inspired $N_D = 20 \dots 40$ transition with per-shot all-to-all and routed 2Q counts and single-clock hardware timing metrics.
- `results/bench_release_suite.json`: Multi-thread CPU scaling, $\ge 50$-shot pivot-policy Pareto tables, 4-architecture routing, `demo_adapter` 5-platform scorecards, TFIM-6 QWC batching, `--hw-virt`, and 50k-shot noisy Helios validation.
- `results/bench_external_audit.json`: Live external-tool comparison audit (`Qiskit Aer` and `Clifft`).

## Archived historical snapshots (`benchmarks/hero/results/`)

Earlier snapshots (`bench_option1_aer.json`, `bench_option2_pennylane.json`, `bench_session_a.json`, `bench_session_a_extra.json`, `e2_hero_task2.json`, `e5_bench_clifft.json`, `e6_exact_dp.json`, `e6_hard_dp.json`, `e7_joint_completion.json`, `e8_noisy_helios.json`, `e8_high_signal.json`, `session3_h3_ensemble.json`, `session5_synthesis.json`, `session6_laptop_sim.json`, `v2_hero_task2_joint.json`, `v2_laptop_sim.json`) are kept as frozen historical provenance records. All published v1.0.0 tables and figures draw from the single-commit `results/` release datasets above.
