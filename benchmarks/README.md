# Paper 1 Benchmark Drivers & Archived Data

Archived JSON datasets backing Tables 3–12 and Figures 3–5 of Paper 1 live in `benchmarks/data/`:

- `probe_816d8a5_unification.json` — Single-commit (`main @ 816d8a5`) probe-shot unification across all 1,053 circuits: 800 post-selected RQCs (`800/800` match with PACTS $t_{\mathrm{eff}}$), 60 large-$t$ grids, 120 shallow grids, 52 Toffoli benchmarks, and 21 structured $T$ circuits (Tables 3–4, Table 10, Fig. 3).
- `block1_hero_scaling.json` — Large-scale structured and arithmetic scaling up to $n=100, t=597$ (Table 9, Fig. 3(b), Fig. 5) and structured `--cap` runs (Table 6(b), Fig. 4(a)).
- `block2_6way_lineage.json` — Single-thread head-to-head comparison across five PBC engines with $300\,\mathrm{s}$ timeouts (Table 8, Table 12, Fig. 5).
- `block3_paper1_closure.json` — Exact brute-force virtualization subsets (`11/11` at $n=25, t=22, C=6$), `10/10` exact static + adaptive runs at $n=49, t=49, C=16$ (Table 6(a)), and `40/40` exact commuting qubit-reuse optima on shallow `E8` grids (Table 3).
- `item3_stability_and_partial.json` — 20-seed probe-shot stability check across 40 random grids (`rqc_5x5_t22`, `rqc_7x7_t49`, Tables 3 & 10) and live `816d8a5` rerun of all 17 rows of paired Toffoli `--cap` cascades (Tables 7 & 11, Fig. 4(b)).

## Upstream Comparison Baselines (Not Bundled)

External baseline implementations are referenced cleanly rather than redistributed here:

- **CompHybPBC (Peres & Galvão, *Quantum* 7, 1126, 2023):** `https://github.com/fcrperes/CompHybPBC` (unmodified Python implementation).
- **PACTS (Peres et al., arXiv:2610.30315, 2026):** `https://github.com/fcrperes/PACTS` (unmodified Python/Qiskit Aer implementation).
- **PBC_cpp / PBC_cpp_opt:** faithful 2023 C++17 port and 2025 compressed-statevector C++17 fork.

Note: the archived driver scripts in this directory (`run_block*.py`, `run_item3_checks.py`) record the exact commands and seeds used on Apple M4 (macOS, 1 thread unless noted); update the binary paths at the top of `common.py` / `run_item3_checks.py` to point to `./build/pbc` and your local clones of the upstream baselines if re-running the full lineage comparison.
