# `pbc-minmem`: Minimal-Memory Adaptive Compilation & Register-Capped Hybrid PBC

Standalone, dependency-free C++17 compiler and simulator for **minimal-memory adaptive Pauli-based computation (PBC)** and **register-capped hybrid PBC** across $T/T^\dagger$, $\mathrm{CS}/\mathrm{CS}^\dagger$, $\mathrm{CCZ}/\mathrm{CCX}$, and continuous-angle phase rotations $P(\theta)$.

Companion software repository to:
> E. F. Galvão and F. C. R. Peres, *Minimal-Memory Adaptive Compilation and Register-Capped Hybrid Pauli-Based Computation* (working draft, 2026).

*(Repository status: private during coauthor review; intended for public release with archived version tag upon arXiv submission. See sibling repository `pbc-aot` for the companion paper on OpenQASM 3.0 AOT compilation, distributed 2-QPU PBC, and small-server / hybrid blind PBC.)*

---

## Key Capabilities

1. **Confluent Free-Subgroup Closure (`--free-groups`)** *(Paper Section 3)*
   - Generalizes single-gate free-$T$ deletion (`--free-gadgets`) to arbitrary free subgroups of multi-qubit magic blocks ($\mathrm{CS}/\mathrm{CS}^\dagger$, $\mathrm{CCZ}/\mathrm{CCX}$) and commuting rotation groups, collapsing rank-$1$ $\mathrm{CS}/\mathrm{CCZ}$ to Clifford ($S^{\pm 1}/\mathrm{CZ}$), rank-$2$ $\mathrm{CCZ}$ to Pauli, and all-free blocks to identity.
2. **Two-Sided Early Readouts, Cut-Entropy Reordering, and Partial-Readout Completion (`--two-sided`, `--reorder`, `--complete-readouts`)** *(Paper Section 4)*
   - Inserts commuting products of final readouts as early as legal, minimizing live quantum memory to the exact cut-entropy floor $L(D)=S_{\Gamma_o}(D)$ via a commuting qubit-reuse-seeded beam search (`GammaCut`).
   - Eliminates the $n-m$ partial-readout cut penalty via post-closure stabilizer completion (`--complete-readouts z|xyz`).
3. **Compressed Live Statevector Engine (`--mbqc`, `--sv-mode compressed`)** *(Paper Sections 2 & 6)*
   - Lazily activates magic blocks only when touched by a quantum Pauli measurement and projects them out immediately afterward, keeping memory exponential only in the live register ($\le L_{\max}+k_{\max} \le \min(g,n+1)$) rather than $t$ or $n$.
4. **Register-Capped Hybrid PBC (`--cap C --adaptive`)** *(Paper Section 5)*
   - Virtualizes only the entanglement bottleneck of $|\Gamma_o\rangle$ needed to enforce any fixed hardware qubit cap $C \ge 0$, combining exact all-pattern cut profiles (Lemma V), adaptive type-branching decision trees with Bernstein/Bennett concentration, provably optimal unitary Clifford QPDs for $\mathrm{CS}$ ($\ell_1 = 5/2$) and $\mathrm{CCZ}$ ($\ell_1 = 11/4$), per-block hybrid physical lowering, and partial free-subgroup cascades with $2^{|R_{\mathrm{pre}}|}$ branch-tableau certification.

---

## Build & Verification

Requires only a C++17 compiler (`g++` or `clang++`) and `make` (zero external libraries).

```bash
# Build compiler binary (build/pbc) with -Wall -Wextra (0 warnings)
make -j4

# Run all 25 automated C++ unit & integration test suites (848 tests)
make -j4 test
```

### Independent Theory Verification (Python 3 + NumPy)

All theorems, propositions, and planted-error controls are independently verified under [`verification/`](verification/README.md):

```bash
python3 verification/check_counting.py
python3 verification/verify_lazy_invariance.py
python3 verification/check_register.py
python3 verification/check_partial_cap.py
```

---

## Quick Start

```bash
# Minimal-memory adaptive compilation + exact compressed statevector sampling (1,000 shots)
./build/pbc --task1 circuits/bench/cuccaro cuccaro_2_7t --mbqc --reorder --shots 1000 --seed 1

# Partial-readout circuit (m < n) with post-closure stabilizer completion
./build/pbc --task1 <dir> <circuit> --mbqc --reorder --complete-readouts xyz --shots 100

# Register-capped hybrid PBC with adaptive decision trees and partial CCZ cascades
./build/pbc --task2 <dir> <circuit> --cap 3 --adaptive --precision 0.05 --confidence 0.99 --threads 4 --seed 7

# Full CLI reference
./build/pbc --help
```

---

## Repository Layout

- `src/` — Standalone C++17 implementation (`rot_reduce.cpp`, `hybrid_cap.cpp`, `pbc_compiler.cpp`, `clifford_tableau.cpp`, `statevector.cpp`, etc.).
- `tests/` — 25 C++ test suites, CLI test script (`test_cli.sh`), hybrid-cap fixtures (`tests/cap/`), and golden regressions.
- `circuits/` — Benchmark circuits (Toffoli families, structured Trotter/QAOA circuits, toy examples).
- `verification/` — Independent Python verification scripts with planted-error controls for Paper Sections 2–5.
- `benchmarks/` — Paper 1 benchmark drivers and archived JSON datasets (`benchmarks/data/`). Upstream comparison baselines (`CompHybPBC` and `PACTS`) are **not** bundled here; see `benchmarks/README.md` for upstream URLs and exact commit hashes.

---

## License

To be finalized with coauthors prior to public release.
