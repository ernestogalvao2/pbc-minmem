# Reproducing the two PBC papers

Run `make paper-check` at the repository root with Make, a C++17 compiler and Python 3.10 or later. It builds the executable and writes [the small-circuit study](../results/paper-cpu.json) to `build/paper.json` without changing the saved results. The [driver](../examples/paper_checks.py) needs only the Python standard library. It copies each circuit into a fresh directory and runs both CPU paths with the same random seed.

## What each result means

| Claim | How to check it | Scope |
| --- | --- | --- |
| Task 1 can consume seven states and peak at three | Compare [layers](../examples/paper/chain_layers.qasm) and [sweep](../examples/paper/chain_sweep.qasm). Use the first three JSON rows. | Figure 1 and Table 5 (Appendix F.2) in the theory paper. The two orders are supplied explicitly. |
| Early readouts give a peak at most min(n+1, floor(t/2)+1, floor((t+m)/3)+1) | The layered order with early readouts has peak four, saturating the full-readout bound for this order. | For t positive, fixed unmerged T injections and m commuting readouts with optimal completion (single-readout slope t/3). A lower bound for a fixed list uses the joint injection and output measurement on arbitrary inputs. |
| A CS or CCZ resource occupies two or three slots on arrival | Compare native and synthesized pairs in [examples/paper](../examples/paper/). See [gadget tests](../tests/test_magic_gadgets.cpp). | Whole blocks, counting the incoming state. Consumed qubits and live slots measure different costs. |
| A hybrid plan fits a specified cap | Compare the four rows with `modeled_peak` and check `live` and `counters.peak_live`. The [cap tests](../tests/test_hybrid_cap.cpp) also exercise channel identities. | The model covers the selected plan. A maximum over sampled trajectories alone cannot certify all branches. |
| Planning and weighting affect the shot count | Run [compare_memory.py](../examples/compare_memory.py) with the six-spin fixture. Compare fixed plans with and without the tighter bound, then compare the two binomial rows at cap two. | The analytic tree for the four-spin chain illustrates a particular choice. The software selects plans heuristically and its capped CLI takes one measured bit. |

## Checking the four-spin profile

The first four wires are indexed from zero in the files and from one in the equations. An H, T, H sequence rotates about X. A CX, T, CX sequence rotates about ZZ. The final Hadamards select X readouts. The script reconstructs the axes from these operations. It enumerates the 16 possible Z products surviving the prefix and the 16 possible X products commuting with the suffix. Of the surviving Z products, keep those commuting with every early X product. Subtract the dimensions of the two remaining spaces from four. This gives the model's retained count at each cut. The incoming state adds one to the largest pre-arrival count.

| Schedule | Retained qubits after successive arrivals, including the empty cut | Observed peak |
| --- | --- | --- |
| Forward in layers | 0, 1, 2, 3, 4, 4, 4, 0 | 5 |
| Early readouts in layers | 0, 1, 2, 3, 3, 2, 1, 0 | 4 |
| Early readouts in a sweep | 0, 1, 2, 1, 2, 1, 1, 0 | 3 |

Only the peak is measured by the adapter. The retained profiles come from the independent calculation. The enumeration is specific to this small example. The compiler uses binary linear algebra. The driver checks that no chain injection disappeared in preprocessing.

## A parity expectation with native blocks

The [mixed circuit](../examples/paper/mixed.qasm) starts with three plus states, applies CS on wires 0 and 1, H on wire 1 and CCZ on all three, then rotates each wire by π/4 about X. Two CX gates encode the Z parity in wire 2. The [alternative circuit](../examples/paper/mixed_synth.qasm) realizes the same phases with T and T-dagger gates. For a single Pauli product, change local bases as required and route the parity to the only measured wire.

```sh
./build/pbc --task2 examples/paper/mixed.qasm --cap 3 --adaptive --opt-sampling \
  --precision 0.05 --confidence 0.99 --threads 1 --seed 7 --reference-backend
```

Direct evolution gives p = 0.58838835 and hence a sign expectation 1 − 2p = −0.17677670. With default optimal `joint` completion and the companion paper's symmetric CS channel expansion, the cap-three native run uses 4,247 samples and estimates p = 0.6239, or −0.2478 for the sign (within the requested tolerance of 0.05 on the probability / 0.10 on the expectation). The printed probability is rounded. This example uses one observable.

## Reading the checks

The driver compares final amplitudes for equivalent circuits and calculates the ideal output probabilities directly. For each Task 1 setting it checks equality of the two CPU histograms at the same seed and total variation below 0.05 against the ideal law at 8,192 shots. A seeded agreement can miss errors shared by both paths. Different standard libraries may draw different samples.

For Task 2 the JSON records the requested target check and a separate regression threshold. Even a correct 99% interval can miss. To avoid rejecting a valid implementation for an ordinary fluctuation, the regression threshold uses the constant-weight Hoeffding expression at failure probability 1e−8 with the printed weight norm. Neither a single observation nor this regression test establishes coverage.

Each row stores its input digest and command arguments. Append the top-level backend flags in turn. The source digest covers the Makefile, C++ sources and headers, and both Python drivers, using the paths and hashes in the order shown in the script. [Benchmark instructions](../benchmarks/README.md) cover the larger runs. [Device notes](backend.md) distinguish measurement requests from dependent feedback rounds.
