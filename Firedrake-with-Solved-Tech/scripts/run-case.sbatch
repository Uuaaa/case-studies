#!/usr/bin/env bash
#SBATCH --job-name=firedrake-amg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:15:00
set -euo pipefail
: "${FIREDRAKE_BUNDLE:?Export the absolute bundle directory}"
PYTHON=${PYTHON:-python3}
# Request the partition, memory, CPUs and one GPU in the sbatch command for your site.
# Activate the compatible Firedrake/HYPRE/CUDA/SDK environment before submission.
exec "$PYTHON" "$FIREDRAKE_BUNDLE/scripts/run-benchmarks.py" "$@"
