# PBC-MinMem option reference

Generated from the current build with `./build/pbc --help`. The [usage guide](usage.md) explains which combinations to use, estimator assumptions and limitations.

```text
PBC-MinMem — Pauli-Based Computation compiler and simulator
  (C++ port of Peres & Galvao, Quantum 7, 1126 (2023))

Usage:
  ./build/pbc --task1 <dir> <circuit> [options]
  ./build/pbc --task1 <circuit.qasm> [options]    (auto scratch dir)
  ./build/pbc --task2 <dir> <circuit> [options]
  ./build/pbc --task2 <circuit.qasm> [options]    (auto scratch dir)

Arguments:
  <dir>           Directory containing the input .qasm file
  <circuit>       Name of the .qasm file (without extension)
  <circuit.qasm>  Path to a .qasm file (runs in a temp dir cleaned up on exit)

Task 1 options (PBC compilation + simulation):
  --shots N          Number of shots (default: 1024)
  --paths N          Paths to file / greedy paths (default: 0)
  --dummy            Use coin-flip instead of statevector sim
  --greedy-order N   Greedy optimizer order (default: -1 = off)
  --seed N           RNG seed (default: 0 = random)
  --threads N        Number of threads (default: 1)
  --h-gadget         Gadgetize internal H gates for larger phase poly regions
  --mbqc             Use MBQC tableau pipeline (incremental CliffordTableau)
  --o1               Use O1-order tableau pipeline + Theorem 1 weight recording
  --lc [N]           LC pre-optimisation (implies --o1). N = max LC iterations (default: 1000)
  --precompile ORDER 1WQC pre-compilation (ORDER: o1, o2, o3)
  --rus-cap K        Max rungs of a repeat-until-success ladder for rz/p/u1 with a
                     non-dyadic angle (default 20; string and --mbqc pipelines)
  --allow-rus-failure
                     Exit 0 instead of 2 on physical runs when bounded RUS ladders
                     incur failures or eps_sys >= precision
  --free-gadgets     Delete free T/T† gadgets before compiling (normal-form
                     theory of arXiv:2610.30315; output law unchanged); Task 1 also
                     reduces CS/CCZ blocks with a free qubit to Clifford + Z
                     measurement.  No rotations (use --free-groups).  Any Task 1
                     pipeline; Task 2: T/T†
                     only, before the virtual gadgets are chosen
  --merge-commuting  Merge T/T† gates whose rotation-frame axes are equal up to
                     sign, after moving each back past commuting gates (unitary;
                     Task 1, any pipeline)
  --free-groups      --merge-commuting, then reduce every group of commuting T/T†
                     and every CS/CCZ block by its free subgroup: free parts measured
                     with auxiliary qubits, the rest restricted to the outcome
                     (classically controlled Clifford), all-free gates deleted;
                     iterated.  Rotations rz/p/u1 (generic angle): deleted if
                     free, else kept.  Output law unchanged.  Task 1 only;
                     supersedes --free-gadgets
  --two-sided        --free-groups, then measure early every product of readouts
                     that commutes with all magic gates still to come (auxiliary
                     qubits).  The live magic register is then bounded by the gates
                     done and by the gates to come (about half as large when there
                     are fewer T gates than twice the qubits).  Output law
                     unchanged.  Task 1 only
  --reorder          --two-sided, after putting the magic gates in a new order
                     (only gates whose Paulis commute are exchanged) chosen to
                     lower the live magic register; kept only if the predicted
                     register drops.  Output law unchanged.  Task 1 only
  --complete-readouts [off|z|xyz|joint]
                     Complete partial readouts (m < n) with a commuting stabilizer
                     basis on unread qubits AFTER free-group closure, for early
                     readouts and --reorder (bare flag = xyz; Task 1 default: off).
                     'joint' runs Paper 1 Thm 3.2 optimal joint completion, achieving
                     floor((t+m)/3)+1 (and floor((g+m)/3)+b_max for blocks). Default
                     for Task 2 --cap (use 'z' for legacy Z completion).
  --group-rank-cap K Largest rank of a group of commuting T gates for the four
                     flags above (default 12, 1..63).  A larger value lets a whole
                     layer of commuting rotations on more qubits form one group
  --nf-tree          Write the normal-form PBC tree (reference branch, types,
                     branchers, adaptive layers) to <dir>/output/NF_tree.txt
  --sv-mode M        Statevector representation of the magic register (default and
                     --mbqc pipelines): auto (= compressed, exponential in peak live width)
                     eager (inherited, 2^t), lazy, compressed
  --msi-name NAME    MSI output file name (default: MSI)
  --output-name NAME Output file name (default: Compilation_data)
  --resources-name N Resources file name (default: Resources_data)

Task 2 options (hybrid PBC):
  --vq N             Number of virtual gadgets, first in circuit order
                     (= virtual qubits for Clifford+T input)
  --max-magic M      Instead: virtualize the gadgets that leave <= M physical
                     magic qubits with the fewest samples (exact minimum)
  --cap C            [cap] Instead: virtualize T/T†, rz(theta), CS/CS†, CCZ/CCX gadgets
                     until EVERY sample's live magic register is <= C (gate-level
                     sampling; every sample is compiled in the order the selection assumed)
  --adaptive         [cap] Use adaptive decision-tree virtualization
                     (Bernstein sample count; falls back to static if no fewer samples)
  --bennett          [cap --adaptive] Tighten Bernstein to Bennett inequality
  --opt-sampling     [cap] Optimal subtree-l1 importance sampling (Lambda^2 <= E[W^2]) + Zubkov-Serov Binomial bound
  --hw-virt          [cap] Enable hardware-aware virtualization cost J(V) (links --hw-profile/--target-arch)
  --w-cx F           [cap] Routing/CX cost weight in J(V)
  --w-age F          [cap] Age/T2 risk weight in J(V)
  --w-fb F           [cap] Feedback DAG depth weight in J(V)
  --w-var F          [cap] Variance log(l1^2) weight in J(V) (default: 1.0)
  --over-cap K       [cap] Allow up to K noise-driven virtualizations when reg_base <= cap
  --over-cap-l1 F    [cap] Max L1 multiplier for --over-cap (default: 2.5)
  --max-v N          [cap] Max virtualized gates / tree depth (1..48, default: 16)
  --max-leaves N     [cap] Max adaptive tree leaves (1..262144, default: 4096)
  --observables FILE [cap] Batch multi-observable Task 2 (QWC grouping + shared shot pool)
  --no-lower-blocks  [cap] Keep unvirtualized CS/CCZ blocks monolithic instead of
                     lowering them to diagonal 3-T/7-T when that lowers live register
  --no-partial-reduce [cap] Disable partial free-subgroup reduction of CS/CCZ blocks
  --precision F      Maximum additive error (Hoeffding epsilon; default: 0.01)
  --confidence F     Confidence level (default: 0.99)
  --greedy-order N   Greedy optimizer order (default: -1 = off)
  --seed N           RNG seed (default: 0 = random)
  --threads N        Number of threads (default: 1)
  --msi-name NAME    MSI output file name (default: MSI)
  --resources-name N Resources file name (default: Resources_data)

Controller, lifetime, and profiling options (Task 1 --mbqc or Task 2 --cap):
  --reference-backend      Gate-by-gate CPU adapter + counters (1 thread, compressed)
  --null-backend           No-statevector controller adapter (coin-flip bits, <=63 live)
  --noisy-backend          Modular Monte Carlo Pauli/Kraus noisy LiveBackend (<=26 live)
  --noise-preset P         Noise preset: helios|sc|ion|none (default: from profile or helios)
  --noise-only C           Isolate channel: all|2q|mcmr|t2
  --eps-1q F               Override 1q depolarizing probability
  --eps-2q F               Override 2q depolarizing probability
  --eps-ro F               Override MCMR readout bit-flip probability
  --t1-us F                Override idle T1 relaxation time in us (0 = infinite)
  --t2-us F                Override idle T2 coherence time in us (0 = infinite)
  --idle-scale F           Multiply idle step duration (for ZNE scaling, default: 1.0)
  --blast-radius           Profile per-read feedback blast radius (feedback vs frame-only)
  --mitigate M             PBC-native mitigation: none|rem|protect-k|zne|pec
  --protect-k K            Top-K feedback reads for --mitigate protect-k (default: 3)
  --profile-latency        Measure offline compile, inter-step classical latency, and qubit lifetimes
  --hw-report              Print/emit 5-platform timing & MaxAge/T2 scorecard (single pass)
  --pivot-policy P         Pivot qubit retirement: newest|lifo (default), oldest|fifo,
                           deadline, weighted, lookahead, or hw-aware
  --max-age K              Age threshold for --pivot-policy deadline (0 = unlimited)
  --age-weight L           Age weight lambda for --pivot-policy weighted (default: 1.0)
  --horizon H              Lookahead horizon 1..3 for --pivot-policy lookahead (default: 2)
  --hw-profile FILE        Load declarative device topology/calibration JSON profile
  --target-arch ARCH       Preset profile & defaults: ion-qccd|neutral-atom|sc-heavyhex|ftqc-lattice
  --target-width W         With --task1 --reorder, allow peak live register up to W
  --opt OBJ                With --task1 --reorder: width|area|max-age|cx|feedback-depth
  --min-area               With --reorder, accept equal-peak orders with smaller qubit-step area
  --trace-shot FILE        Write shot-0 prepare/measure_release stream as JSONL
  --json FILE              Write structured JSON summary to FILE ('-' for stdout)
  --scratch                Copy input into an auto-cleaned temporary working directory
  --work-dir DIR           Copy input into DIR and write intermediate files there

Examples:
  ./build/pbc --task1 circuits/ToyExample1/ Toy1-input --shots 2048
  ./build/pbc --task2 circuits/ToyExample2/ Toy2-input-hybrid --vq 1
```

## Additional v2.0 CLI flags and provenance fields

- `--allow-rus-failure`: allows a physical CLI run (Task 1 `--mbqc` or Task 2 `--cap`) to exit `0` even when bounded repeat-until-success (RUS) ladders incur failures or the systematic error bound $\varepsilon_{\mathrm{sys}} = \min\{1, \Lambda_{\mathrm{abs}} \min(1, L_{\max} 2^{-h})\}$ reaches or exceeds the target tolerance $\varepsilon$. Without this flag, physical runs return exit code `2` in those cases.
- Provenance JSON fields: every JSON summary includes `"synthetic"` (`true`/`false`) and `"result_kind"` (`"physical"`, `"synthetic_profile"`, or `"synthetic_dummy"`). Explicit `--null-backend` runs omit physical `"histogram"` (Task 1) and `"probability"`/`"expectation_z"`/`"precision"`/`"confidence"` (Task 2) fields. Reporting flags (`--hw-report`, `--target-arch`, `--hw-profile`) preserve the physical sampling backend unless `--null-backend` or `--dummy` is explicitly passed.
