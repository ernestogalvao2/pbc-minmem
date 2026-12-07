# Fork-specific golden references

`compare.sh` uses a file here instead of `../ref_opt/` when one with the same name exists.
At present there are none: the fork's 137 runs are byte-identical to `PBC_cpp_opt`.

History:
- 2026-12-02 (4f89436, "one Task-1 code path"): the 5 `*_hg.txt` runs (`--h-gadget`) were
  here. The fork had stopped printing the H-gadget auxiliary measurement (`c_hgadget`) as an
  extra first output bit; `PBC_cpp_opt` still printed it.
- 2026-12-02 (later): `PBC_cpp_opt` got the same fix, so `../ref_opt/*_hg.txt` were replaced by
  its corrected outputs (identical to the files that were here) and this folder was emptied.
  `ref_opt/` = `PBC_cpp_opt/tests/golden/ref/` again, file for file.
- 2026-12-03 (branch plan-2b, B3 fix): Task 2 (hybrid, string and MBQC) used the LAST
  outcome of a sample as the output bit. The T-count optimizer can leave a gadget measurement
  after the readout (a T carried to the end of an unmeasured qubit), so the estimate came from a
  gadget's coin flip. Fixed: the output is the readout (classical target c_stab[0]).
  - The 10 runs that changed are here (Toffoli0-hybrid vq1/vq2, Toy2-input-hybrid vq1, hybrid_2q
    vq1/vq2; string and --mbqc).
  - Exact values (Qiskit Statevector):
    - Toy2-input-hybrid p = 0.1464: ref_opt 0.540, now 0.164 (±0.1);
    - Toffoli0-hybrid p = 0: ref_opt 0.508/0.479, now −0.012/0.023;
    - hybrid_2q p = 0.5: both fine.
  - The faithful port PBC_cpp is correct (0.145, 0.009). PBC_cpp_opt and `main` (magic-v1)
    still have the bug.
- 2026-12-03 (later): PBC_cpp_opt got the B3 fix and regenerated those 10 references (identical
  to the files that were here), so `../ref_opt/` received them and this folder was emptied again
  (same on `main`, commit 536dbd1).
- 2026-12-05 (review fixes, EG's decision): `--h-gadget` prints a warning on stderr (Task 1
  without `--dummy`, Task 2): its histograms are not the law of the circuit (wrong on 5 of the 11
  golden circuits, 4000 shots against the default pipeline;
  `../../../../review_fixes_2026-12-05/hgadget_probe_2026-12-05.txt`). The golden runs capture
  stderr, so the 11 `*_hg.txt` runs now
  differ from `PBC_cpp_opt` by exactly two warning lines and one blank line (checked: the same
  diff in all 11 files, nothing removed). They are here; `../ref_opt/` is unchanged.
- 2026-12-05 (later, EG: "do the warn in the opt repo too"): `PBC_cpp_opt` got the same warning (same
  text; its `--h-gadget` histograms are wrong on the same 5 circuits). Its regenerated 11 references are
  byte-identical to the files that were here, so `../ref_opt/` received them and this folder was emptied
  again. `ref_opt/` = `PBC_cpp_opt/tests/golden/ref/` file for file.
