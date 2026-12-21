# MPI Distributed Statevector Backend (`PBC-MinMem`)

Distributes the $2^W$-amplitude live magic register across $P = 2^r$ MPI ranks using the exact same `LiveBackend` interface as the CPU, MPS, and CUDA backends.

- **Local qubits (`0..W-r-1`)** execute via each rank's multi-ISA SIMD kernels (`NEON` on ARM64, `AVX2+FMA` on x86-64, portable scalar fallback).
- **Distributed qubits (`W-r..W-1`)** exchange slices via `MPI_Sendrecv`, `MPI_Allreduce`, and `MPI_Alltoallv`.
- **Steady-state HPC regime (`W >= r`)**: `prepare()` redistributes contiguous `(rank, b)` slices via non-blocking `MPI_Isend`/`MPI_Irecv`, and local-pivot `measure_release()` requires only a single 8-byte `MPI_Allreduce`.

## Build & Self-Test (Local OpenMPI / MPICH)

```bash
make pbc-mpi
make test_mpi_backend   # runs mpirun -np 2 and -np 4 exact verification
```

## Example: Distributed Harvard hIQP / Eagle / Heron on Slurm (e.g., MareNostrum 5)

```bash
#!/bin/bash
#SBATCH --job-name=pbc_mpi
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=16   # P = 64 = 2^6 ranks (+6 qubits of distributed RAM)
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00

module load gcc openmpi
make pbc-mpi
srun ./build/pbc_mpi path/to/harvard_hiqp_48q.qasm --reorder --shots 10 --seed 7
```
