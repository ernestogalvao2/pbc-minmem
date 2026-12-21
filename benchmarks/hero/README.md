# Published Hardware-Circuit Benchmarks (`benchmarks/hero/`)

Self-contained circuit generators, exact mathematical verifiers, arbitrary-width destructive profiler, and archived JSON benchmark datasets backing Section 6.2–6.3 of the companion theory paper and Sections 4.2 & 5.4 of the software paper (`docs/PBC-MinMem.pdf`).

## Quick verification (~15 s, zero external packages beyond Python 3.10+ and NumPy)

From the repository root after building `build/pbc`:

```sh
make -j4 pbc
python3 benchmarks/hero/reproduce_hero.py --quick
```

This verifies:
1. Exact unitaries and published Clifford-point stabilizers for **IBM 127q Eagle / 156q Heron kicked Ising** ($O_{10}$, $O_{17}$), **Harvard–QuEra 48-logical-qubit hypercube IQP**, and **Google 53q Sycamore OTOC** (`generators/verify_generators.py`).
2. Exact 2-$T$ synthesis of $\sqrt{\mathrm{iSWAP}}$, Willow $\mathrm{iSWAP}$-like($\varphi=0.35$), Quantinuum Helios $R_{ZZ}(\pi/2)$, and `PBC-MinMem` native continuous-angle RUS ladders (`generators/verify_synthesis.py`).
3. Arbitrary-width (`W_peak > 31`) destructive profiling cross-checked against C++ `NullBackend` (`tools/wide_profiler.py --validate`).
4. Live exact Born-rule sampling smoke tests on IBM Eagle $O_{17}$ ($W_{\mathrm{peak}}=10$ under `--complete-readouts joint`) and Google Sycamore 53q OTOC ($K=20, N_D=24, W=13$ and $K=18, N_D=50, W=17$).

## Archived JSON results (`results/`)

- `bench_option1_aer.json` & `bench_session_a.json` & `bench_session_a_extra.json`: Controlled single-thread Apple M4 comparisons against Qiskit Aer 0.18.4 (`statevector`, `extended_stabilizer`, and `matrix_product_state`), 10-seed Sycamore $N_D=50$ frontier, and multi-core shot scaling (`1–8` threads).
- `bench_option2_pennylane.json`: Controlled single-thread comparison against PennyLane 0.45.1 / Catalyst 0.15.0 `ppm_compilation`.
- `session3_h3_ensemble.json`: 10-seed ensemble profiles for Google 53q Sycamore OTOC.
- `session5_synthesis.json`: Continuous-angle RUS vs. Ross–Selinger $k$-$T$ synthesis, $\sqrt{\mathrm{iSWAP}}$, Willow $\varphi$-ablation, and Helios expander scaling.
- `session6_laptop_sim.json`: Archived v1.0 stand-alone exact unbiased Born-rule laptop simulations across all four hardware families (including full-chip 127q Eagle and 156q Heron $d=5$ sampling and 8-angle IBM continuous-$\theta_h$ curves).
- `v2_laptop_sim.json`: Refreshed v2.0 SIMD + default `joint`-completion exact laptop simulations backing Paper 1 Table 4 / Fig. 4 and software paper Table `tab:large` (2m16s total on Apple M4, 0 RUS failures, all `Z62` angles within $0.04\text{--}2.51\sigma$ of exact 19q SV).
- `v2_hero_task2_joint.json`: Refreshed v2.0 default-`joint` Task 2 live-cap runs backing Paper 1 Table 3 (`tab:hero-task2`) plus live v2.0 `joint` vs. `xyz` Task 1 completion widths (matching Paper 1 Sec. 6.2; `e2_hero_task2.json` and `e7_joint_completion.json` are preserved as earlier snapshots).
- `e2_hero_task2.json`: Hero-scale Task 2 live-cap hybrid estimation on 53q Sycamore OTOC and 127q IBM Eagle circuits.
- `e4_fidelity_breakeven.json`: End-to-end hardware fidelity break-even analysis across published device error models (Sycamore, Willow, Eagle, Quantinuum Helios, and $d=17$ FTQC).
- `e5_bench_clifft.json`: Controlled single-thread head-to-head benchmark against Unitary Foundation's `Clifft 0.15.0`.
- `e6_exact_dp.json` & `e6_hard_dp.json`: Exact dynamic-programming optimality-gap validation of `--reorder` ($B=30$) across 27 solvable circuits including 2D Ising grids and NP-hard linear rank-width graphs.
- `e7_joint_completion.json`: Paper 1 Theorem 3.2 polynomial-time joint readout completion vs. local `--complete-readouts xyz` across published partial-readout IBM Eagle and Google Sycamore circuits (with exact marginal checks).
- `e8_noisy_helios.json` & `e8_high_signal.json`: Standalone closed-loop noisy `LiveBackend` Monte-Carlo trajectory validation under Quantinuum Helios error rates (Eagle $Z_{62}$ 50k-shot decomposition, high-signal 53q Sycamore, and side-by-side 12q fixed vs. adaptive PBC).
