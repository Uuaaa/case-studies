// SPDX-License-Identifier: LGPL-2.1-or-later
#include "pangulu_solver.h"
#include <chrono>
#include <cuda_runtime_api.h>
#include <pangulu.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  void check(pangulu_status_t status, const char *operation)
  {
    if (status != 0)
      throw std::runtime_error(std::string(operation) + " failed (PanguLU status " +
                               std::to_string(status) + ")");
  }

  struct Resources
  {
    pangulu_handle_t handle{};
    pangulu_matrix_t matrix{};
    pangulu_vector_t rhs{}, solution{};
    void *device_rhs = nullptr, *device_solution = nullptr;

    Resources() = default;
    Resources(const Resources &) = delete;
    Resources &operator=(const Resources &) = delete;
    ~Resources()
    {
      if (solution) pangulu_vector_destroy(solution);
      if (rhs) pangulu_vector_destroy(rhs);
      if (matrix) pangulu_matrix_destroy(matrix);
      if (device_solution) pangulu_device_free(handle, device_solution);
      if (device_rhs) pangulu_device_free(handle, device_rhs);
      if (handle) pangulu_destroy(handle);
    }
  };
}

std::vector<double> solve_csc(gmm::csc_matrix<double>& matrix,
                              const std::vector<double>& rhs)
{
  const auto n = gmm::mat_nrows(matrix);
  if (n == 0 || n > INT32_MAX || rhs.size() != n || gmm::mat_ncols(matrix) != n)
    throw std::runtime_error("Expected a square matrix and matching right-hand side");
  const auto nnz = matrix.jc[n];
  std::vector<std::int64_t> offsets(matrix.jc.begin(), matrix.jc.begin()+n+1);
  std::vector<std::int32_t> rows(matrix.ir.begin(), matrix.ir.begin()+nnz);
  auto &values = matrix.pr;
  std::vector<double> solution(n);
  Resources gpu;
  check(pangulu_create(0, &gpu.handle), "create");
  check(pangulu_config_set(gpu.handle, PANGULU_REORDERING_METHOD, L0), "configure L0");
  check(pangulu_reordering_algo_set(gpu.handle, PANGULU_REORDERING_ALGO_ND), "configure ND");
  check(pangulu_matrix_create(&gpu.matrix, PANGULU_MATRIX_LAYOUT_CSC, n, n,
                              offsets.back(), 1, offsets.data(), rows.data(), values.data(),
                              PANGULU_R_64I, PANGULU_R_32I, PANGULU_R_64F,
                              PANGULU_LU, PANGULU_MEMORY_HOST), "create matrix");
  const auto bytes = static_cast<std::size_t>(n) * sizeof(double);
  check(pangulu_device_alloc(gpu.handle, &gpu.device_rhs, bytes), "allocate RHS");
  check(pangulu_device_alloc(gpu.handle, &gpu.device_solution, bytes), "allocate solution");
  check(pangulu_device_copy(gpu.handle, gpu.device_rhs, rhs.data(), bytes,
                            PANGULU_COPY_HOST_TO_DEVICE), "upload RHS");
  check(pangulu_multiple_vector_create(&gpu.rhs, n, 1, n, gpu.device_rhs,
                                       PANGULU_R_64F, PANGULU_MEMORY_DEVICE), "create RHS");
  check(pangulu_multiple_vector_create(&gpu.solution, n, 1, n, gpu.device_solution,
                                       PANGULU_R_64F, PANGULU_MEMORY_DEVICE), "create solution");
  auto phase = [&](const char *label, auto kind, bool solve = false) {
    auto synchronize = [] {
      const auto status = cudaDeviceSynchronize();
      if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    synchronize();
    const auto begin = std::chrono::steady_clock::now();
    check(pangulu_execute(gpu.handle, kind, gpu.matrix,
                          solve ? gpu.solution : nullptr, solve ? gpu.rhs : nullptr), label);
    synchronize();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    std::cout << label << "_s=" << seconds << '\n';
    return seconds;
  };
  const double analysis = phase("analysis", PANGULU_PHASE_ANALYSIS);
  const double numeric = phase("numeric", PANGULU_PHASE_NUMERIC_FACTORISATION);
  const double backsolve = phase("backsolve", PANGULU_PHASE_SOLVE, true);
  std::cout << "total_solver_s=" << analysis + numeric + backsolve << '\n';
  check(pangulu_device_copy(gpu.handle, solution.data(), gpu.device_solution, bytes,
                            PANGULU_COPY_DEVICE_TO_HOST), "download solution");
  std::vector<double> residual(n);
  gmm::mult(matrix, solution, residual);
  gmm::add(gmm::scaled(rhs, -1.0), residual);
  const double rhs_norm = gmm::vect_norm2(rhs);
  const double relative = gmm::vect_norm2(residual) / rhs_norm;
  std::cout << "relative_residual=" << relative << '\n';
  if (!(rhs_norm > 0 && relative <= 1.e-8)) throw std::runtime_error("Residual check failed");
  return solution;
}
