# PBC-MinMem option reference

Generated verbatim from the current build with `./build/pbc --help`. The [usage guide](usage.md) explains which combinations to use, `--observables` syntax, Python API defaults, estimator assumptions, and limitations.

```text
PBC-MinMem 1.0.0 — Pauli-Based Computation compiler and simulator
  (builds on CompHybPBC: Peres & Galvao, Quantum 7, 1126 (2023))

Usage:
  ./build/pbc --task1 <dir> <circuit> [options]
  ./build/pbc --task1 <circuit.qasm> [options]    (auto scratch dir)
  ./build/pbc --task2 <dir> <circuit> [options]
  ./build/pbc --task2 <circuit.qasm> [options]    (auto scratch dir)
  ./build/pbc --help | -h | --version

Arguments:
  <dir>           Directory containing the input .qasm file
  <circuit>       Name of the .qasm file (without extension)
  <circuit.qasm>  Path to a .qasm file (runs in a temp dir cleaned up on exit)

Conventions:
  Histogram keys list measurement outcomes left-to-right in measure-statement
  order (bit 0 = first measure line; reverse of Qiskit display order).

Task 1 options (PBC compilation + simulation):
  --shots N          Number of shots (default: 1024)
  --paths N          Paths to file / greedy paths (default: 0)
  --dummy            Use coin-flip instead of statevector sim
  --greedy-order N   Greedy optimizer order (default: -1 = off)
  --seed N           RNG seed (default: 0 = random)
  --threads N        Number of threads (default: 1)
  --mbqc             Use MBQC tableau pipeline (default in Task 1; accepted explicitly
                     for compatibility; optional in Task 2 --vq; Task 1 dispatches to
                     the t-independent O((q_count+b_max)^2) CompactTableau with dynamic
                     wide --dummy support beyond 64 live slots, falling back to
                     newest for weighted/lookahead/hw-aware above 64 live slots;
                     legacy PbcStateMbqc is kept for --greedy-order >= 0, --paths,
                     --sv-mode eager/lazy, and Task 2 --cap)
  --legacy-string    Use legacy string-tableau pipeline in Task 1 (pre-MBQC fallback)
  --o1               Use O1-order tableau pipeline + Theorem 1 weight recording
  --rus-cap K        Max rungs of a repeat-until-success ladder for rz/p/u1 with a
                     non-dyadic angle (1..52, default 20; --mbqc and --legacy-string)
  --allow-rus-failure
                     Exit 0 instead of 2 on physical runs when bounded RUS ladders
                     incur failures (Task 1) or eps_sys >= precision (Task 2)
  --sim-direct-rz    Opt-in classical simulation mode (Task 1 CompactTableau): inject
                     rz(theta), t, and tdg deterministically onto the compressed live
                     statevector without 20-rung RUS ladders (zero RUS error, -1 live
                     qubit on surface/QLDPC codes; supports native reset and per-shot
                     Pauli noise x_err/y_err/z_err/depol1/pauli_noise)
  --sv-fp32          Use single-precision std::complex<float> in CompactTableau's
                     compressed live statevector (2x less RAM, raises live cap to 30)
  --out-b8 FILE      Write Task 1 shot bitstrings in Stim-compatible bit-packed .b8
                     format (LSB-first per shot) for PyMatching / ldpc ingestion
  --free-gadgets     Delete free T/T† gadgets before compiling (output law unchanged);
                     Task 1 also reduces CS/CCZ blocks with a free qubit to Clifford +
                     Z measurement. No rotations (use --free-groups). Any Task 1
                     pipeline; Task 2: T/T† only, before virtual gadgets are chosen
  --merge-commuting  Merge T/T† gates whose rotation-frame axes are equal up to
                     sign, after moving each back past commuting gates (unitary;
                     Task 1, any pipeline)
  --free-groups      --merge-commuting, then reduce every group of commuting T/T†
                     and every CS/CCZ block by its free subgroup: free parts measured
                     with auxiliary qubits, the rest restricted to the outcome
                     (classically controlled Clifford), all-free gates deleted;
                     iterated aux-free pre-closure also collapses commuting same-span
                     CS/CS†/CCZ pairs up to diagonal Cliffords and merges commuting
                     same-axis rz/p/u1 rotations (snapping pi/4 multiples), deleting
                     free rotations. Output law unchanged. Task 1 only; supersedes
                     --free-gadgets
  --two-sided        --free-groups, then measure early every product of readouts
                     that commutes with all magic gates still to come (auxiliary
                     qubits). Output law unchanged. Task 1 only
  --reorder          --two-sided, after putting the magic gates in a new order
                     (only gates whose Paulis commute are exchanged) chosen to
                     lower the live magic register; does not raise predicted peak
                     without --target-width. Output law unchanged. Task 1 only
  --complete-readouts [off|z|xyz|joint]
                     Complete partial readouts (m < n) with a commuting stabilizer
                     basis on unread qubits AFTER free-group closure, for early
                     readouts and --reorder (bare flag = xyz; Task 1 default: off).
                     'joint' runs optimal joint completion (Theorem 3.2), achieving
                     floor((t+m)/3)+1 (and floor((g+m)/3)+b_max for blocks). Default
                     for Task 2 --cap ('joint' or 'z' supported under --cap).
  --group-rank-cap K Largest rank of a group of commuting T gates for the four
                     flags above (default 63, 1..63)
  --prepass M        Cost-guarded pre-compilation portfolio: auto (default with
                     --free-groups/--two-sided/--reorder), off, ssa (clean-ancilla
                     SSA), resynth (Pauli-frame subspace pre-closure + Z_8 phase-poly
                     re-synthesis: cubic-radical, collective-parity, TODD), or full
                     (Task 1 only; strict no-regression cost guard)
  --readout-only-m1  Opt-in single-readout (m=1) readout-only compiler and exact
                     sampler: d_X spectator compression, c_aux-faithful L1c/L2_fast,
                     peeled sparse adjoint Fourier (dyadic stoch_k0 / mix2 /
                     SWITCH+TRI block_mix2 / shallow adapt_block2), and JIT
                     pair-contraction fallback (Task 1 & Task 2 --cap Clifford+T,
                     m=1 only; falls back cleanly when ineligible or unimproved)
  --ro-max-states N  State cap for --readout-only-m1 L2/Fourier passes
                     (default 200000, 1000..10000000)
  --ro-force-sample  In Task 2 --cap --readout-only-m1, bypass the zero-shot
                     exact Fourier analytic mean and run the RO quantum/tree
                     sampler instead (for benchmarking quantum execution)
  --nf-tree          Write the normal-form PBC tree (reference branch, types,
                     branchers, adaptive layers) to <dir>/output/NF_tree.txt
  --sv-mode M        Statevector representation of the magic register (Task 1 --mbqc
                     and --legacy-string): auto (= compressed, exponential in peak live width)
                     eager (2^t, <=26 total), lazy, compressed
  --msi-name NAME    MSI output file name (default: MSI)
  --output-name NAME Output file name (default: Compilation_data)
  --resources-name N Resources file name (default: Resources_data)

Task 2 options (hybrid PBC):
  --vq N             Number of virtual gadgets, first in circuit order
                     (= virtual qubits for Clifford+T input; no rz/p/u1)
  --max-magic M      Instead: virtualize the gadgets that leave <= M physical
                     magic qubits with the fewest samples (exact minimum; no rz/p/u1)
  --cap C            [cap] Instead: virtualize T/T†, rz(theta), CS/CS†, CCZ/CCX gadgets
                     until EVERY sample's live magic register is <= C (gate-level
                     sampling; every sample is compiled in the order the selection assumed)
  --adaptive         [cap] Use adaptive decision-tree virtualization
                     (Bernstein/Bennett or binomial with --opt-sampling; falls back to static if no fewer samples)
  --bennett          [cap --adaptive] Tighten Bernstein to Bennett inequality
  --opt-sampling     [cap] Optimal subtree-l1 importance sampling (Lambda^2 <= E[W^2]) + Zubkov-Serov Binomial bound
  --hw-virt          [cap] Enable hardware-aware virtualization cost J(V) (default weights: w-cx=0.15, w-age=0.10, w-fb=0.25, w-var=1.0)
  --w-cx F           [cap] Routing/CX cost weight in J(V) (default with --hw-virt: 0.15)
  --w-age F          [cap] Age/T2 risk weight in J(V) (default with --hw-virt: 0.10)
  --w-fb F           [cap] Feedback DAG depth weight in J(V) (default with --hw-virt: 0.25)
  --w-var F          [cap] Variance log(l1^2) weight in J(V) (default: 1.0)
  --over-cap K       [cap] Allow up to K noise-driven virtualizations when reg_base <= cap
  --over-cap-l1 F    [cap] Max L1 multiplier for --over-cap (>= 1.0, default: 2.5)
  --max-v N          [cap] Max virtualized gates / tree depth (1..48, default: 16)
  --max-leaves N     [cap] Max adaptive tree leaves (1..262144, default: 4096)
  --observables FILE [cap] Batch multi-observable Task 2 (QWC grouping + per-group shared shots)
  --no-lower-blocks  [cap] Keep unvirtualized CS/CCZ blocks monolithic instead of
                     lowering them to diagonal 3-T/7-T when that lowers live register
  --no-partial-reduce [cap] Disable partial free-subgroup reduction of CS/CCZ blocks
  --precision F      Maximum additive probability error (epsilon in (0,1); default: 0.01)
  --confidence F     Confidence level in (0,1) (default: 0.99)
  --greedy-order N   Greedy optimizer order (default: -1 = off)
  --seed N           RNG seed (default: 0 = random)
  --threads N        Number of threads (default: 1)
  --msi-name NAME    MSI output file name (default: MSI)
  --resources-name N Resources file name (default: Resources_data)

Controller, lifetime, and profiling options (default Task 1 or Task 2 --cap):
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
  --blast-radius           Profile per-read feedback blast radius (Task 1 --mbqc only)
  --mitigate M             PBC-native mitigation: none|rem|protect-k|zne|pec (Task 1 --mbqc only)
  --protect-k K            Top-K feedback reads for --mitigate protect-k (default: 3)
  --profile-latency        Measure offline compile, inter-step classical latency, and qubit lifetimes
  --hw-report              Print/emit 5-platform timing & MaxAge/T2 scorecard (single pass)
  --ctrl-step-us F         Pin per-read classical controller step (us, >= 0) for deterministic
                           --hw-report / routed reports (default: measured p50, or 0 if no inter-step waits)
  --pivot-policy P         Pivot qubit retirement: newest|lifo (default), oldest|fifo,
                           deadline, weighted, lookahead, or hw-aware
  --batch-readout [M]      Parallel commuting-batch readout (Task 1 --mbqc): off (default),
                           strict (in-order), or dag (bounded-window wave batching; bare flag = dag).
                           Caps live width at sequential W_peak unless --target-width W is set
  --max-age K              Age threshold for --pivot-policy deadline (0 = unlimited)
  --age-weight L           Age weight lambda for --pivot-policy weighted (default: 1.0)
  --horizon H              Lookahead horizon 1..3 for --pivot-policy lookahead (default: 2)
  --hw-profile FILE        Load declarative device topology/calibration JSON profile
  --target-arch ARCH       Preset profile & defaults: ion-qccd|neutral-atom|sc-heavyhex|ftqc-lattice
  --target-width W         With --task1 --reorder, allow peak live register up to W
  --opt OBJ                With --task1 --reorder: width|area|max-age|cx|feedback-depth
  --min-area               With --reorder, accept equal-peak orders with smaller qubit-step area
  --reorder-exact-k N      With --reorder, run exact bitmask DP when post-reduction K <= N (0..20, default: 0)
  --export-schedule FILE   Write compiled adaptive PBC schedule IR (schema v1 JSON) to FILE
  --trace-shot FILE        Write shot-0 prepare/measure_release stream as JSONL
  --json FILE              Write structured JSON summary to FILE ('-' for stdout; logs go to stderr)
  --scratch                Copy input into an auto-cleaned temporary working directory
  --work-dir DIR           Copy input into DIR and write intermediate files there

Examples:
  ./build/pbc --task1 examples/five_t.qasm --reorder --shots 2048
  ./build/pbc --task2 tests/cap/e2e_ising6x3.qasm --cap 2 --adaptive --opt-sampling
```
