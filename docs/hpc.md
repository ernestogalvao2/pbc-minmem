# CPU baseline and site evaluation

## Run without a scheduler

Use one checkout per independent build. The examples require Python 3.10+ and its standard library. The C++ executable has no Python dependency. Use a writable scratch filesystem with enough room for intermediates.

```sh
make -j4 pbc
python3 examples/compare_sampling.py > build/sampling.json
python3 examples/hybrid_sweep.py --seeds 7 17 37 --out runs/first.json
bash examples/run-array.sh
```

The local shell example runs array entry 0. Each job uses a temporary directory and creates a new result file. Neither script contacts a service. Output includes the binary digest and input digests. Preserve the compiler version, build flags and processor model separately for timing comparisons.

## Slurm template

From the repository root on a cluster where the binary is accessible to compute nodes, adapt account, partition and modules to the site. Use a compatible toolchain on build and compute nodes. Run `sbatch examples/run-array.sh` once. Each of four tasks runs one fixture, both memory budgets, both sampling policies and three seeds with both CPU implementations. One CPU per task is intentional. The array writes `runs/<array-job-id>/<index>.json`. Set `PBC_RESULTS` to a shared permanent path before submission to select another destination. The script prefers `SLURM_TMPDIR` for local scratch when present.

For a local dry run of all entries, set a new output folder for each attempt.

```sh
export PBC_RESULTS="$(mktemp -d)"
for i in 0 1 2 3; do
  SLURM_ARRAY_TASK_ID=$i SLURM_ARRAY_JOB_ID=local bash examples/run-array.sh
done
```

The shell logic has been exercised locally. A site scheduler, resource allocation for accelerators and job submission to a QPU are outside the test.

## Opt-in MPI and CUDA backends for large live widths

When exact single-shot simulation exceeds a single workstation's RAM (`W_peak > 26`), use the optional `LiveBackend` plug-ins outside the core zero-dependency `pbc` build:

- **Distributed MPI CPU statevector ([`backends/mpi/`](../backends/mpi/)):** `make pbc-mpi && make test_mpi_backend` distributes the $2^W$-amplitude register across $P = 2^r$ MPI ranks with non-blocking slice exchanges and single-scalar `MPI_Allreduce` readouts (exact match verified on 2 and 4 ranks; `--seed 0` safely broadcasts rank-0 entropy to all ranks).
- **CUDA GPU statevector sketch ([`backends/gpu/`](../backends/gpu/)):** untested single-GPU `CudaLiveBackend` source sketch (header syntax checked locally via `make check-gpu-headers`; build and validate against `ReferenceBackend` on NVIDIA GPU nodes with `make -C backends/gpu GPU_ARCH=sm_90`).
- **Multi-core single-node runs:** `PBC-MinMem` uses dynamic chunked scheduling via a shared atomic counter across `--threads`, plus ARM64 NEON / x86-64 AVX2+FMA SIMD kernels and deferred-top fusion (halving peak RAM on default `newest` single-qubit blocks). On HPC clusters, launching independent single- or few-thread processes via Slurm arrays still gives optimal linear shot throughput on small-`W` workloads.

## Where to place the classical controller

In a live PBC shot the quantum processor retains the state while the classical controller updates a table of Pauli operators and chooses the next gates. A reserved supercomputer node can perform those updates if it can receive each readout and dispatch the next operation within the device's timing budget. Otherwise, run the time-critical decisions on a local controller and use the supercomputer to plan schedules, distribute independent work and combine results. Section 2 (Figures 1, 2, and 4) of the [software report](PBC-MinMem.pdf) shows the injection gadget, the adaptive measurement-and-reuse loop, and the three-phase workflow.

Measure latency from the end of readout to the first dependent gate. Include data transfer in both directions and classical processing. Record the median, high percentiles, maximum and missed deadlines. The number of calls to `measure_release` counts returned bits. Only the dependency structure tells you which delays must add in sequence.

| Site capability | Integration choice | First measurement |
| --- | --- | --- |
| CPU only | Run the reference and fast simulators with a common seed | Histogram or estimator agreement, wall time and peak live wires |
| Persistent low-latency control with mid-circuit readout | Place the C++ adapter near the device, hold a session across reads | Time from physical readout to the next dependent operation |
| Device with no live callbacks | Use the CPU adapter for offline resource estimates | Gate counts, peak occupancy and returned bits |
| Independent circuit jobs only | Use the site for offline studies or independently executable circuits | Queue and upload overhead, feasible batch size |

A scheduler launches an allocation. Do not make a new scheduling request for each adaptive measurement. Within a shot the unmeasured wires can carry entanglement. Independent samples offer a more natural level of parallelism. The current array distributes benchmark cases. Splitting one estimator across jobs requires a defined global sample budget and independent streams, with the signed weights preserved.

Before a hardware pilot, obtain a public capability description or a mock endpoint, supported gate and reset semantics, controller timing limits, the scheduler template, and an approved shot budget. Use site-managed authentication outside the repository. No credentials are needed to run these examples. Use `--null-backend --profile-latency --hw-report` (and `--target-arch` for your device coupling graph) on the target compute node first to measure local per-step controller latency, Steiner-tree routing overhead, and worst-case qubit dwell time before connecting to a live device.

## Funding and Infrastructure Acknowledgement

This work was carried out within the EuroQHPC-Integration (EuroQHPC-I) project (Grant Agreement No. 101159808), funded by the European High-Performance Computing Joint Undertaking (EuroHPC JU) and the Digital Europe Programme. We acknowledge the EuroQCS-Spain consortium—led by the Barcelona Supercomputing Center (BSC-CNS) in partnership with the Institut de Física d'Altes Energies (IFAE) and the International Iberian Nanotechnology Laboratory (INL)—for access to and technical support on the MareNostrum Ona quantum computing partition integrated with the MareNostrum 5 supercomputer.
