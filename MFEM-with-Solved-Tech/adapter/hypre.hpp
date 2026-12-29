#pragma once
#include "base.hpp"
#include <mpi.h>
#include <HYPRE.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_IJ_mv.h>
#include <omp.h>
static_assert(sizeof(HYPRE_BigInt) == 4 && sizeof(HYPRE_Real) == 8);
#ifdef GPU
constexpr auto location = HYPRE_MEMORY_DEVICE;
constexpr auto execution = HYPRE_EXEC_DEVICE;
#else
constexpr auto location = HYPRE_MEMORY_HOST;
constexpr auto execution = HYPRE_EXEC_HOST;
#endif
struct Hypre {
    int n;
    vector<int> idx;
    Buffer<int> rows;
    Buffer<double> output;
    HYPRE_IJMatrix mat;
    HYPRE_IJVector rhs, sol;
    HYPRE_ParCSRMatrix A;
    HYPRE_ParVector B, X;
    HYPRE_Solver amg = nullptr, ksp = nullptr;
    static vector<int> range(int n) {
        vector<int> v(n);
        std::iota(v.begin(), v.end(), 0);
        return v;
    }
    explicit Hypre(Data &d) : n(d.n), idx(range(n)), rows(idx.data(), n), output(d.x.data(), n) {
        vector<int> widths(n);
        for (int i = 0; i < n; i++)
            widths[i] = d.ptr[i + 1] - d.ptr[i];
        Buffer<int> sizes(widths.data(), n), cols(d.col.data(), d.nz);
        Buffer<double> vals(d.a.data(), d.nz), b(d.b.data(), n);
        OK(HYPRE_IJMatrixCreate(MPI_COMM_SELF, 0, n - 1, 0, n - 1, &mat));
        OK(HYPRE_IJMatrixSetObjectType(mat, HYPRE_PARCSR));
        OK(HYPRE_IJMatrixInitialize_v2(mat, location));
        OK(HYPRE_IJMatrixSetValues(mat, n, sizes.p, rows.p, cols.p, vals.p));
        OK(HYPRE_IJMatrixAssemble(mat));
        OK(HYPRE_IJMatrixGetObject(mat, (void **)&A));
        auto init = [&](HYPRE_IJVector &v, HYPRE_ParVector &w, double *src) {
            OK(HYPRE_IJVectorCreate(MPI_COMM_SELF, 0, n - 1, &v));
            OK(HYPRE_IJVectorSetObjectType(v, HYPRE_PARCSR));
            OK(HYPRE_IJVectorInitialize_v2(v, location));
            OK(HYPRE_IJVectorSetValues(v, n, rows.p, src));
            OK(HYPRE_IJVectorAssemble(v));
            OK(HYPRE_IJVectorGetObject(v, (void **)&w));
        };
        init(rhs, B, b.p);
        init(sol, X, output.p);
        sync_device();
    }
    double setup(const char *) {
        const int coarse = std::getenv("COARSE_SIZE") ? std::stoi(std::getenv("COARSE_SIZE")) : 8;
        const int smooth = std::getenv("SMOOTH") ? std::stoi(std::getenv("SMOOTH")) : 2;
        const int coarse_sweeps =
            std::getenv("COARSE_SWEEPS") ? std::stoi(std::getenv("COARSE_SWEEPS")) : smooth;
        const double threshold =
            std::getenv("STRENGTH") ? std::stod(std::getenv("STRENGTH")) : 0.25;
        const double weight = std::getenv("WEIGHT") ? std::stod(std::getenv("WEIGHT")) : 1.0;
        OK(HYPRE_ParVectorSetConstantValues(X, 0));
        OK(HYPRE_BoomerAMGCreate(&amg));
        OK(HYPRE_BoomerAMGSetPrintLevel(amg, 0));
        OK(HYPRE_BoomerAMGSetCoarsenType(amg, 8));
        OK(HYPRE_BoomerAMGSetInterpType(amg, 6));
        OK(HYPRE_BoomerAMGSetPMaxElmts(amg, 4));
        OK(HYPRE_BoomerAMGSetStrongThreshold(amg, threshold));
        OK(HYPRE_BoomerAMGSetMaxLevels(amg, 50));
        OK(HYPRE_BoomerAMGSetMaxCoarseSize(amg, coarse));
        OK(HYPRE_BoomerAMGSetCycleType(amg, 1));
        OK(HYPRE_BoomerAMGSetRelaxOrder(amg, 0));
        OK(HYPRE_BoomerAMGSetRelaxWt(amg, weight));
        OK(HYPRE_BoomerAMGSetRelaxType(amg, 18));
        for (int stage = 1; stage <= 3; stage++) {
            OK(HYPRE_BoomerAMGSetCycleRelaxType(amg, 18, stage));
            OK(HYPRE_BoomerAMGSetCycleNumSweeps(amg, stage == 3 ? coarse_sweeps : smooth, stage));
        }
        OK(HYPRE_BoomerAMGSetMaxIter(amg, 1));
        OK(HYPRE_BoomerAMGSetTol(amg, 0));
        OK(HYPRE_ParCSRPCGCreate(MPI_COMM_SELF, &ksp));
        OK(HYPRE_ParCSRPCGSetTwoNorm(ksp, 1));
        OK(HYPRE_ParCSRPCGSetMaxIter(ksp, 500));
        OK(HYPRE_ParCSRPCGSetTol(ksp, 1e-8));
        OK(HYPRE_ParCSRPCGSetAbsoluteTol(ksp, 0));
        OK(HYPRE_ParCSRPCGSetPrintLevel(ksp, 0));
        OK(HYPRE_ParCSRPCGSetPrecond(ksp, HYPRE_BoomerAMGSolve, HYPRE_BoomerAMGSetup, amg));
        return elapsed([&] { OK(HYPRE_ParCSRPCGSetup(ksp, A, B, X)); });
    }
    Sample solve(const double *, double *x) {
        // B is the same resident vector on every repetition.
        OK(HYPRE_ParVectorSetConstantValues(X, 0));
        Sample r;
        r.ms = elapsed([&] { OK(HYPRE_ParCSRPCGSolve(ksp, A, B, X)); });
        OK(HYPRE_ParCSRPCGGetNumIterations(ksp, &r.it));
        OK(HYPRE_ParCSRPCGGetFinalRelativeResidualNorm(ksp, &r.reported));
        OK(HYPRE_IJVectorGetValues(sol, n, rows.p, output.p));
        sync_device();
        output.download(x);
        return r;
    }
    void release() {
        OK(HYPRE_ParCSRPCGDestroy(ksp));
        ksp = nullptr;
        OK(HYPRE_BoomerAMGDestroy(amg));
        amg = nullptr;
    }
    ~Hypre() {
        if (ksp)
            HYPRE_ParCSRPCGDestroy(ksp);
        if (amg)
            HYPRE_BoomerAMGDestroy(amg);
        HYPRE_IJVectorDestroy(sol);
        HYPRE_IJVectorDestroy(rhs);
        HYPRE_IJMatrixDestroy(mat);
    }
};
