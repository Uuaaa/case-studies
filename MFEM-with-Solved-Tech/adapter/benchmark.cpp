#include <unistd.h>
#ifdef LINGLONGAMG
#include "linglongamg.hpp"
#else
#include "hypre.hpp"
#endif
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    std::ofstream out(argv[2]);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    try {
#ifdef GPU
        OK(cudaSetDevice(0));
        cudaDeviceProp prop{};
        OK(cudaGetDeviceProperties(&prop, 0));
        if (string(prop.name).find("A100") == string::npos)
            throw std::runtime_error("Expected A100");
#endif
#ifndef LINGLONGAMG
        OK(MPI_Init(&argc, &argv));
        OK(HYPRE_Initialize());
        OK(HYPRE_SetMemoryLocation(location));
        OK(HYPRE_SetExecutionPolicy(execution));
#ifdef GPU
        OK(HYPRE_SetGpuAwareMPI(0));
        OK(HYPRE_SetSpGemmUseVendor(0));
#else
        int threads = 0;
#pragma omp parallel
        {
#pragma omp single
            threads = omp_get_num_threads();
        }
        if (threads != std::stoi(std::getenv("OMP_NUM_THREADS")))
            throw std::runtime_error("thread count");
#endif
#endif
        {
            Data d(argv[1]);
#ifdef LINGLONGAMG
            LinglongAMG engine(d.n, d.nz, d.ptr.data(), d.col.data(), d.a.data(), d.b.data());
#else
            Hypre engine(d);
#endif
            const int run = std::stoi(argv[4]);
            if (run != 1 && run != 2)
                return 2;
            const double setup = engine.setup(argv[3]);
            auto r = engine.solve(d.b.data(), d.x.data());
            const double rel = d.residual();
            out << "run,pid,setup_ms,solve_ms,iters,reported,true_residual\n"
                << std::setprecision(15) << run << ',' << getpid() << ',' << setup << ',' << r.ms
                << ',' << r.it << ',' << r.reported << ',' << rel << std::endl;
            engine.release();
            if (!r.converged)
                throw std::runtime_error("linglongamg did not converge");
            if (!(rel <= 1e-8) || r.it < 1 || r.it > 500)
                throw std::runtime_error("residual or iteration limit");
        }
#ifndef LINGLONGAMG
        OK(HYPRE_Finalize());
        OK(MPI_Finalize());
#endif
    } catch (const std::exception &e) {
        std::ofstream(string(argv[2]) + ".error") << e.what() << "\n";
        return 1;
    }
}
