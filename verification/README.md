# Supplementary theory checks

These numerical checks accompany the earlier long draft. Numbering below refers to that draft. Checks cover finite instances and some deliberately broken controls. The C++ tests and the examples do not depend on this directory.

For the optional suite use Python 3.10+, NumPy, SciPy and SymPy. Two historical checks need additional project files. For check_tree.py set PBC_PEAKVIRT to the absolute path of peakvirt_2026-12-04 in the original core tree, keeping its sibling modules in place. For complete_control.py set PBC_T5 to T5_retest_2026-12-03 in the same tree. This control is expected to detect the error it injects. These two dependencies are outside the standalone release candidate.

```sh
make pbc
python3 verification/check_register.py 1000 17
python3 verification/check_merged_b3.py 100 20261205 "$PWD" "$(mktemp -d)"
python3 verification/check_counting.py
```

Pass both paths to the merged-class check to exercise the executable. Inspect the control counts as well as the exit status.

| Script | Paper Section / Results Verified |
|---|---|
| `check_counting.py` | Section 2: Lemma 2.4, Proposition 2.5(a)–(d), phase-polynomial rank formula |
| `verify_lazy_invariance.py` | Section 2: Proposition 2.5(e) shot- and frame-invariance of lazy compressed live registers with $T,\mathrm{CS},\mathrm{CCZ}$, RUS ladders, and $n_a\ge 0$ auxiliary measurements |
| `restrict_enum.py`, `groups_formula.py`, `complete_control.py`, `antiunitary.py` | Section 3: Propositions 3.2–3.7, Theorem 3.3, Theorem 3.9, and antiunitary completeness counterexample |
| `check_register.py`, `check_merged_b3.py` | Section 4: Early readouts, two-sided merged-class bound, exact cut function $L(D)=S_{\Gamma_o}(D)$, Bell-pair optimality, zero-memory bare sampling, post-closure completion |
| `exact_qp.py`, `check_tree.py`, `check_ladder_postselect.py` | Section 5.1–5.2: Minimal $P(\theta)$ QPD, Lemma V, sample cut formula $S_b(A)$, adaptive decision trees |
| `check_multi_block_qpd.py` | Section 5.3: Global optimality of $\mathrm{CS}$ ($\ell_1=5/2$) and $\mathrm{CCZ}$ ($\ell_1=11/4$) unitary Clifford QPDs over $\mathcal{C}_2$ and $\mathcal{C}_3$, dual witnesses, and hybrid lowering |
| `check_partial_cap.py` | Section 5.4: Free-Subgroup Preservation Lemma, type-only cascade invariance, exact Toffoli cascades, and $2^{|R_{\mathrm{pre}}|}$-branch tableau vs. exact SV SVD |

Additional examples

```bash
python3 verification/verify_lazy_invariance.py
python3 verification/check_partial_cap.py
```
