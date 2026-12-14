#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
[[ $# == 2 ]] || { echo "Usage: $0 {elastic-layer|acoustic-flat|aquifer-layer} NEW_OUTPUT_DIR" >&2; exit 2; }
case "$1" in elastic-layer|acoustic-flat|aquifer-layer) ;; *) echo "Unknown case: $1" >&2; exit 2;; esac
exe=$(cd "${BUILD_DIR:-"$root/build"}" && pwd)/getfem_case
test -x "$exe"
mkdir -p "$(dirname "$2")"
mkdir "$2"
cd "$2"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-40}
export OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
"$exe" "$root/cases/$1/model.txt" 2>&1 | tee run.log
