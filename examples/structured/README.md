# Curated Structured-Circuit Examples

Self-contained OpenQASM 2 benchmarks illustrating adaptive PBC compilation (`--reorder`, `--complete-readouts joint`, and the cost-guarded `--prepass auto` portfolio) across structured quantum algorithms, non-local Clifford encodings, and honest structural barriers.

Run the full verification suite from the repository root:

```sh
make pbc
make structured-check
```

## Fixtures

| File | Family | Raw qubits | Key property |
| --- | --- | ---: | --- |
| `aqft_cop_pg_n32_b5.qasm` | Catalytic phase-gradient AQFT ($n=32, b=5$) | 47 | SSA splits reused ancillas: $W=21 < n=32$ ($O(\log(n/\varepsilon))$ scaling), $1.9\times$ fewer magic qubits, $3.4\times$ fewer CX |
| `aqft_kmb_pg_n24_b2.qasm` | KMB-2025 brickwork coherent AQFT sandwich ($n=24, b=2$) | 33 | SSA unlocks constant $W=16 < n=24$, $1.8\times$ fewer magic qubits, $3.1\times$ fewer CX |
| `bk_hubbard_1d_L16_d2.qasm` | Bravyi–Kitaev 1D Fermi–Hubbard ($L=16, d=2$) | 32 | Non-local $O(\log n)$ Fenwick strings compile to constant $W=7$ (exact laptop sampling) |
| `steane7_ising1d_k10.qasm` | Steane `[[7,1,3]]` QEC-encoded 1D Ising ($k=10, d=2$) | 70 | QEC encoding is absorbed into the Clifford frame: constant $W=4$ (exact laptop sampling) |
| `vollaw_clif_ising1d_n64_m2.qasm` | Volume-law Clifford-dressed 1D Ising ($n=64, m=2$) | 64 | Volume-law post-Clifford absorbed; `--complete-readouts joint` yields constant $W=6$ (exact laptop sampling) |
| `cs_iqp_k16.qasm` | Uniform complete-graph $K_{16}$ `CS`-IQP | 16 | Collective-parity resynthesis collapses `240 -> 17` magic, $W: 17 \to 2$, $25\times$ fewer CX |
| `cs_iqp_g16_rand.qasm` | Random $G(16, 1/2)$ `CS`-IQP (hardness contrast) | 16 | Generic BMS17 ensemble stays at $W = \Theta(n)$ (`W = 10`), respecting sampling hardness |
| `qaoa_k16_p1_cs.qasm` | All-to-all $K_{16}$ `CS`-angle QAOA ($p=1$) | 16 | Collective-parity pass cuts magic $7.8\times$ (`256 -> 33`) and CX $2.6\times$ while $X$-mixer keeps $W=17$ |
| `qrom_smooth_k5.qasm` | Smooth-function unary-iteration QROM ($k=5$) | 9 | Free-group reduction collapses `360 -> 3` magic ($120\times$), $W=3$ |
| `ea_mm_cubic_n10.qasm` | EA-scrambled cubic $\mathcal{MM}^\#$ Hidden Shift ($n=10$) | 10 | Pauli-frame subspace pre-closure + cubic-radical pass collapses `141 -> 0` magic ($W=0$, deterministic secret output) |
| `dillon_psap_n8.qasm` | Certified non-$\mathcal{MM}^\#$ degree-4 Dillon $PS_{ap}$ ($n=8$) | 9 | Structural barrier contrast: stays non-trivial (`W = 12`) after `--prepass` |
| `msd_15to1_phys15q.qasm` | Physical 15-qubit `[[15,1,3]]` Reed–Muller MSD factory | 15 | Resynthesis collapses ideal `15 T -> 1 T†`, $W: 5 \to 1$, $44\times$ fewer CX |
| `lcu_unif_k4_s6_4step.qasm` | 4-step uniform LCU block-encoding of 6q TFIM ($k=4$) | 13 | Emergent `ssa+resynth` synergy cuts magic `330 -> 174` ($1.9\times$) and CX `2853 -> 1134` ($2.5\times$) |
| `qsvt_tfim_k3_d4.qasm` | Degree-4 QSVT on 1D TFIM block-encoding ($k=3, m=1$) | 10 | Resynthesis cuts magic `156 -> 90` ($1.73\times$) and CX `894 -> 515` ($1.74\times$) |
