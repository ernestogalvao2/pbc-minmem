# Online Compressed-Window MPS Backend (`PBC-MinMem` — Experimental)

**Experimental prototype** implementing the same 4-callback `LiveBackend` interface (`begin_shot`, `prepare`, `measure_release`, `end_shot`) as the core exact CPU, MPI, and CUDA backends. It is kept outside the default `pbc` binary so the core CLI remains strictly exact.

- **Exact when untruncated:** all Clifford entanglement stays absorbed in the classical PBC Pauli frame, and the 1D MPS operates strictly on the compressed $W_{\mathrm{peak}}$-qubit live magic register. When bond dimension is uncapped ($\chi \ge 2^{\lfloor W/2\rfloor}$, `--eps 0`), output distributions match the exact statevector.
- **Approximate when truncated:** capping bond dimension (`--chi`) or raising the SVD cutoff (`--eps`) trades fidelity for polynomial memory. On 2D volume-law circuits with raw birth-order sites and small $\chi$, truncation error can be large; always inspect `min_step_fidelity` and `total_trunc_error` printed in the runner summary.

## Build & Self-Test

```bash
make pbc-mps
make test_mps_backend   # exact match vs ReferenceBackend + active chi=2 truncation norm test + W=30 smoke test
```

## Example Usage

```bash
./build/pbc_mps path/to/circuit.qasm --reorder --pivot-policy oldest \
  --shots 10 --seed 7 --chi 64 --eps 1e-12
```
