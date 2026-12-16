#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODE=${1:-adapter}
[[ "$MODE" == adapter || "$MODE" == cpu || "$MODE" == all ]] || { echo 'Usage: build-adapter.sh [adapter|cpu|all]' >&2; exit 2; }
BUILD=${FIREDRAKE_ADAPTER_BUILD_DIR:-"$ROOT/work/build"}
mkdir -p "$BUILD"
CXX=${CXX:-c++}
MPICXX=${MPICXX:-mpicxx}
base=(-std=c++17 -O3 -march=x86-64-v3 -Wall -Wextra -I"$ROOT/adapter")
read -r -a extra <<< "${CXXFLAGS:-}"
if [[ "$MODE" != cpu ]]; then
  : "${LINGLONGAMG_ROOT:?Set LINGLONGAMG_ROOT to your separately installed SDK}"
  : "${CUDA_HOME:?Set CUDA_HOME to the matching CUDA Toolkit}"
  sdk_include="$LINGLONGAMG_ROOT/include"
  [[ -f "$sdk_include/linglongamg.h" ]] || sdk_include="$LINGLONGAMG_ROOT/lib"
  test -f "$sdk_include/linglongamg.h"
  cuda_lib=${CUDA_LIB_DIR:-"$CUDA_HOME/lib64"}
  cuda=(-DGPU -I"$CUDA_HOME/include" -L"$cuda_lib" -Wl,-rpath,"$cuda_lib" -lcudart)
  sdk=(-I"$sdk_include" -L"$LINGLONGAMG_ROOT/lib" -Wl,-rpath,"$LINGLONGAMG_ROOT/lib" -llinglongamg)
  "$CXX" "${base[@]}" "${extra[@]}" -shared -fPIC "$ROOT/adapter/adapter.cpp" "${sdk[@]}" "${cuda[@]}" -o "$BUILD/firedrake_linglongamg.so"
  "$CXX" "${base[@]}" "${extra[@]}" -DLINGLONGAMG "$ROOT/benchmarks/benchmark.cpp" "${sdk[@]}" "${cuda[@]}" -o "$BUILD/linglongamg"
fi
if [[ "$MODE" == cpu || "$MODE" == all ]]; then
  : "${HYPRE_CPU_ROOT:?Set HYPRE_CPU_ROOT to the OpenMP-enabled FP64/int32 HYPRE 3.2.1 installation}"
  "$MPICXX" "${base[@]}" "${extra[@]}" -fopenmp "$ROOT/benchmarks/benchmark.cpp" -I"$HYPRE_CPU_ROOT/include" -L"$HYPRE_CPU_ROOT/lib" -Wl,-rpath,"$HYPRE_CPU_ROOT/lib" -lHYPRE -o "$BUILD/hypre_cpu"
fi
if [[ "$MODE" == all ]]; then
  : "${HYPRE_GPU_ROOT:?Set HYPRE_GPU_ROOT to the CUDA-enabled FP64/int32 HYPRE 3.2.1 installation}"
  "$MPICXX" "${base[@]}" "${extra[@]}" -fopenmp "$ROOT/benchmarks/benchmark.cpp" -I"$HYPRE_GPU_ROOT/include" -L"$HYPRE_GPU_ROOT/lib" -Wl,-rpath,"$HYPRE_GPU_ROOT/lib" -lHYPRE "${cuda[@]}" -o "$BUILD/hypre_gpu"
fi
printf 'Built %s in %s\n' "$MODE" "$BUILD"
