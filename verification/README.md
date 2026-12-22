# Supplementary theory checks

Standalone Python verification scripts accompanying the theoretical bounds and QPD optimality proofs. Checks cover finite instances and planted-error controls. The C++ unit tests and examples do not depend on this directory.

Requires Python 3.10+, NumPy, SciPy, and SymPy.

```sh
make pbc
python3 verification/check_register.py 1000 17
python3 verification/check_merged_b3.py 100 20261205 "$PWD" "$(mktemp -d)"
python3 verification/check_counting.py
python3 verification/check_multi_block_qpd.py
```

Pass both paths to `check_merged_b3.py` to exercise the executable. Inspect the control counts as well as the exit status.

| Script | Scope |
|---|---|
| `check_counting.py` | Counting bounds, lazy register bounds, and phase-polynomial rank identities |
| `verify_lazy_invariance.py` | Shot- and frame-invariance of lazy compressed live registers with $T,\mathrm{CS},\mathrm{CCZ}$, RUS ladders, and $n_a\ge 0$ auxiliary measurements |
| `restrict_enum.py`, `groups_formula.py`, `antiunitary.py` | Commuting Pauli group enumeration, subgroup restriction formulas, and antiunitary completeness counterexample |
| `check_register.py`, `check_merged_b3.py` | Early readouts, two-sided merged-class bound, exact cut function $L(D)$, Bell-pair optimality, bare sampling, and post-closure completion |
| `exact_qp.py`, `check_ladder_postselect.py` | Minimal $P(\theta)$ QPD, sample cut formula, and RUS ladder post-selection checks |
| `check_multi_block_qpd.py` | Global optimality of symmetric $\mathrm{CS}$ ($\ell_1=5/2$) and $\mathrm{CCZ}$ ($\ell_1=11/4$) unitary Clifford QPDs over $\mathcal{C}_2$ and $\mathcal{C}_3$, dual witnesses, and hybrid lowering |
| `check_partial_cap.py` | Free-Subgroup Preservation Lemma, type-only cascade invariance, exact Toffoli cascades, and $2^{|R_{\mathrm{pre}}|}$-branch tableau vs. exact SV SVD |

Additional examples:

```sh
python3 verification/verify_lazy_invariance.py
python3 verification/check_partial_cap.py
```
