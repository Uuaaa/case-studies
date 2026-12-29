#pragma once
#include "base.hpp"
#include <linglongamg.h>
// Own one device matrix and one solver. A fixed matrix accepts successive RHS vectors.
struct LinglongAMG {
    int n;
    Buffer<int> rows, cols;
    Buffer<double> values, rhs, sol;
    linglongamg_csr_t *csr = nullptr;
    linglongamg_handle_t handle = nullptr;
    LinglongAMG(int N, int nz, const int *ia, const int *ja, const double *a, const double *b)
        : n(N), rows(ia, N + 1), cols(ja, nz), values(a, nz), rhs(b, N), sol(b, N) {
        OK(linglongamg_read_csr(&csr, n, n, nz, rows.p, cols.p, values.p));
    }
    double setup(const char *cfg) {
        if (handle)
            throw std::runtime_error("already set up");
        OK(linglongamg_create_from_config(&handle, cfg));
        return elapsed([&] { OK(linglongamg_setup(handle, csr)); });
    }
    Sample solve(const double *b, double *x) {
        OK(cudaMemcpy(rhs.p, b, rhs.bytes, cudaMemcpyHostToDevice));
        OK(cudaMemset(sol.p, 0, sol.bytes));
        linglongamg_vec_t B{n, rhs.p}, X{n, sol.p};
        Sample result;
        result.ms = elapsed([&] { OK(linglongamg_solve(handle, &B, &X)); });
        linglongamg_solve_info_t info{};
        OK(linglongamg_get_solve_info(handle, &info));
        sync_device();
        sol.download(x);
        result.reported = info.relative_residual;
        result.it = info.iterations;
        result.converged = info.converged;
        return result;
    }
    void release() {
        if (handle) {
            OK(linglongamg_destroy(handle));
            handle = nullptr;
        }
    }
    ~LinglongAMG() {
        if (handle)
            linglongamg_destroy(handle);
        linglongamg_csr_destroy(csr);
    }
};
