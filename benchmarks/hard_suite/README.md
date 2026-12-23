# Hard-Instance Benchmark Suite

Fourteen curated OpenQASM 2.0 circuits designed to defeat PBC-MinMem's simplification stack (`t_opt`, iterated `aux_free` + `--free-groups`, `--two-sided`, `--complete-readouts joint`, `--reorder`, and `--readout-only-m1`) across all major structural barriers:

| Circuit | Barrier | $(n, m)$ |
| --- | --- | :---: |
| `tvt_parity_lock_n16.qasm` | Causal minimal-depth ($T$-depth 2 parity-lock $V$) | $(16, 16)$ |
| `tvt_parity_lock_n32.qasm` | Causal minimal-depth ($T$-depth 2 parity-lock $V$) | $(32, 32)$ |
| `butterfly_sandwich_n16_L4.qasm` | Causal log-depth butterfly sandwich | $(16, 16)$ |
| `randcode_tiqp_n16_t48.qasm` | Pure-commuting dense code $T$-IQP (zero causal edges) | $(16, 16)$ |
| `cs_iqp_K12_native.qasm` | Complete-graph $K_{12}$ native $\mathrm{CS}$-IQP ($b_{\max}=2$) | $(12, 12)$ |
| `ccz_iqp_n15_K45_native.qasm` | 3-uniform hypergraph native $\mathrm{CCZ}$-IQP ($b_{\max}=3$) | $(15, 15)$ |
| `sqrt_iswap_4x4_d4.qasm` | Non-Clifford 2Q $\sqrt{\mathrm{iSWAP}}$ on $4\times 4$ grid | $(16, 16)$ |
| `fsim_rus_4x4_d3.qasm` | Continuous RUS $\mathrm{fSim}(0.41, 0.37)$ on $4\times 4$ grid | $(16, 16)$ |
| `fermi_hubbard_jw_n16_r2.qasm` | 2-step 2D spinful Fermi–Hubbard (Jordan–Wigner) | $(16, 16)$ |
| `syk_w4_n16_t48.qasm` | Weight-4 SYK Pauli Trotter | $(16, 16)$ |
| `qaoa_sk_rus_K16_p1.qasm` | Single-layer SK continuous-angle QAOA on $K_{16}$ | $(16, 16)$ |
| `cuccaro_mix_n14_native.qasm` | 2-round Cuccaro adder + $H/T$ mixing (native $\mathrm{CCX}$) | $(14, 14)$ |
| `s4_hardest_ro_exact_n10_t42.qasm` | $m=1$ `--readout-only-m1` `EXACT` Fourier ($C_{\mathrm{mix},2}>1$) | $(10, 1)$ |
| `randpauli_n12_t48_m1.qasm` | $m=1$ `--readout-only-m1` Fourier `CAPPED` ($W=n+1$) | $(12, 1)$ |

Run from `Software/pbc-minmem/` after building `build/pbc`:

```sh
python3 benchmarks/hard_suite/run_hard_suite.py
```

By default results are written to `build/hard_suite_results.json`; pass `--out benchmarks/hard_suite/hard_suite_results.json` to refresh the recorded dataset.
