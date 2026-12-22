# CUDA GPU `LiveBackend` (`PBC-MinMem` — Untested Source Sketch)

**Status:** Untested CUDA source sketch implementing the 4-callback `LiveBackend` interface (`begin_shot`, `prepare`, `measure_release`, `end_shot`). The core `make pbc` build remains 100% zero-dependency. Header syntax is checked on CPU via `make check-gpu-headers`, but `cuda_live_backend.cu` has not yet been compiled with `nvcc` or validated against `ReferenceBackend` on physical NVIDIA GPU hardware in this CPU-only release.

## Build (CUDA Workstation or HPC GPU Node)

```bash
cd backends/gpu
make GPU_ARCH=sm_90   # sm_80 for A100, sm_86/sm_89 for RTX 30/40, sm_90 for H100
```

## Memory Capacity

| GPU | VRAM | Max `W_peak` (ping-pong `complex128`) |
| --- | --- | --- |
| RTX 4090 / A10 | 24 GB | `W = 29` |
| A100 / H100 | 80 GB | `W = 31` |
| Multi-GPU (cuStateVec + NVLink) | 4x–8x H100 | `W = 33–34` |

## Example Slurm Script (MareNostrum 5 ACC H100)

```bash
#!/bin/bash
#SBATCH --job-name=pbc_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

module load cuda gcc
make -C backends/gpu GPU_ARCH=sm_90
```

For multi-GPU runs (`W = 33–34` on 4–8 GPUs, or wider across nodes), combine with `cuStateVec` or pair `MpiStatevectorBackend` (`backends/mpi/`) across GPU nodes with NCCL/CUDA-aware MPI.
