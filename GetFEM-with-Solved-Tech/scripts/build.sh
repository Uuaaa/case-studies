#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build=${BUILD_DIR:-"$root/build"}
config=${GETFEM_CONFIG:-getfem-config}
: "${PANGULU_ROOT:?Set PANGULU_ROOT to the SDK installation}"
cuda=${CUDA_HOME:-/usr/local/cuda}
inc=${CUDA_INCLUDE:-"$cuda/include"}
lib=${CUDA_LIB:-"$cuda/lib64"}
mkdir -p "$build"
read -r -a getfem_libs <<< "$("$config" --libs)"
runtime_paths=()
for flag in "${getfem_libs[@]}"; do
  if [[ $flag == -L* ]]; then runtime_paths+=("-Wl,-rpath,${flag#-L}"); fi
done
# getfem-config emits compiler and linker flags for the selected installation.
"${CXX:-g++}" -O2 -std=c++17 -fopenmp $("$config" --cflags) \
  -I"$inc" -I"$PANGULU_ROOT/include" "$root/adapter/"{getfem_case,pangulu_solver}.cc \
  "${getfem_libs[@]}" "${runtime_paths[@]}" -L"$PANGULU_ROOT/lib" -Wl,-rpath,"$PANGULU_ROOT/lib" -lpangulu \
  -L"$lib" -Wl,-rpath,"$lib" -l:libcudart.so.12 -o "$build/getfem_case"
