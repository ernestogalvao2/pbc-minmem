#!/bin/bash
#SBATCH --job-name=pbc-cpu
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
set -euo pipefail
cd "$(dirname "$0")/.."  # local default
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then cd "$SLURM_SUBMIT_DIR"; fi
cases=(e2e_ising6x3 e2e_ising8 e2e_heis8 e2e_tfim2d_3x3)
i="${SLURM_ARRAY_TASK_ID:-0}"
[[ "$i" =~ ^[0-3]$ ]] || { echo 'Expected task index 0..3' >&2; exit 2; }
dest="${PBC_RESULTS:-runs}/${SLURM_ARRAY_JOB_ID:-local-$$}"
mkdir -p "$dest"
if [[ -n "${SLURM_TMPDIR:-}" ]]; then export TMPDIR="$SLURM_TMPDIR"; fi
python3 examples/hybrid_sweep.py --case "${cases[$i]}" --seeds 7 17 37 --out "$dest/$i.json"
