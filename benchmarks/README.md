# CPU comparisons for the software report

Use the repository root. These Python drivers require only the standard library. Run the hybrid command with a new destination each time.

```sh
make -j4 pbc
make paper-check
python3 examples/large_sampling.py --timings > build/large.json
python3 examples/compare_memory.py > build/memory.json
python3 examples/compare_sampling.py > build/sampling.json
python3 examples/hybrid_sweep.py --seeds 7 17 37 --out build/hybrid.json
```

The recorded files in [results](../results/) contain arguments, input and binary hashes, counts and comparison outputs. The sampling driver checks complete seeded histograms for four circuits in four modes. The hybrid driver checks the printed estimate, sizes and selected plan against the native simulator at two caps for each fixture. Each JSON row pairs two executions with the same seed. CPU wall times include process startup. The C++ backend test also compares signed vectors before rounding.

The [small-circuit checks](../docs/paper-checks.md) cover the shared chain, controlled phases and parity expectation. The large driver checks five full-output workloads. With `--timings` it compares both CPU paths on seeds 7, 17 and 37. Table 7 (Section 4.4) of the software paper reports the median of `wall_s.fused` by input from [large-timing-cpu.json](../results/large-timing-cpu.json). Each clock starts after copying the input and ends when the process returns its output. The memory driver compares completion and shot budgets. The saved CPU timing medians in the software paper use the original three-seed run in [hybrid-cpu.json](../results/hybrid-cpu.json). A repeat should compare counts and probabilities separately from elapsed times.

## Earlier studies

The files below map to the original long manuscript. The legacy Python drivers require the original multi-repository layout, extra circuit generators, baseline programs and earlier experiment outputs. Set PBC_LINEAGE_ROOT to an isolated copy of that layout. They are retained for provenance. The examples above are self-contained.

Archived JSON datasets backing Tables 3–12 and Figures 3–5 of Paper 1 live in `benchmarks/data/`:

- `probe_816d8a5_unification.json` — Single-commit (`main @ 816d8a5`) probe-shot unification across all 1,053 circuits: 800 post-selected RQCs (`800/800` match with PACTS $t_{\mathrm{eff}}$), 60 large-$t$ grids, 120 shallow grids, 52 Toffoli benchmarks, and 21 structured $T$ circuits (Tables 3–4, Table 10, Fig. 3).
- `block1_hero_scaling.json` — Large-scale structured and arithmetic scaling up to $n=100, t=597$ (Table 9, Fig. 3(b), Fig. 5) and structured `--cap` runs (Table 6(b), Fig. 4(a)).
- `block2_6way_lineage.json` — Single-thread head-to-head comparison across five PBC engines with $300\,\mathrm{s}$ timeouts (Table 8, Table 12, Fig. 5).
- `block3_paper1_closure.json` — Exact brute-force virtualization subsets (`11/11` at $n=25, t=22, C=6$), `10/10` exact static + adaptive runs at $n=49, t=49, C=16$ (Table 6(a)), and `40/40` exact commuting qubit-reuse optima on shallow `E8` grids (Table 3).
- `item3_stability_and_partial.json` — 20-seed probe-shot stability check across 40 random grids (`rqc_5x5_t22`, `rqc_7x7_t49`, Tables 3 & 10) and live `816d8a5` rerun of all 17 rows of paired Toffoli `--cap` cascades (Tables 7 & 11, Fig. 4(b)).

## Published hardware-circuit & external-stack benchmarks (`benchmarks/hero/`)

Exact OpenQASM 2 circuit generators, mathematical verifiers, arbitrary-width destructive profiling tools, and frozen JSON datasets backing Section 6.2–6.3 of `docs/PBC-paper1.pdf` and Sections 4.2 & 5.4 of `docs/PBC-MinMem.pdf` (including Qiskit Aer `statevector` / `extended_stabilizer` / `matrix_product_state` and PennyLane/Catalyst `ppm_compilation` benchmarks) live in [benchmarks/hero/](hero/README.md). Verify them self-contained with:

```sh
python3 benchmarks/hero/reproduce_hero.py --quick
```

## Upstream Comparison Baselines (Not Bundled)

External baseline implementations are referenced cleanly rather than redistributed here:

- **CompHybPBC (Peres & Galvão, *Quantum* 7, 1126, 2023):** `https://github.com/fcrperes/CompHybPBC` (unmodified Python implementation).
- **PACTS (Peres et al., arXiv:2610.30315, 2026):** `https://github.com/fcrperes/PACTS` (unmodified Python/Qiskit Aer implementation).
- **Qiskit Aer (`statevector`, `extended_stabilizer`, `matrix_product_state`):** `https://github.com/Qiskit/qiskit-aer` (v0.18.4).
- **PennyLane / Catalyst (`ppm_compilation`):** `https://docs.pennylane.ai/` (v0.45.1 / v0.15.0).
