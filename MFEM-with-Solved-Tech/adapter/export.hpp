#include "mfem.hpp"
#include <fstream>
#include <algorithm>
static int export_system(mfem::HypreParMatrix &A, const mfem::Vector &B) {
    if (mfem::Mpi::WorldSize() != 1 || A.Height() != B.Size())
        return 3;
    mfem::SparseMatrix D;
    A.GetDiag(D);
    int n = D.Height();
    auto I = D.GetI(), J = D.GetJ();
    auto a = D.GetData();
    std::vector<int> row(n + 1), col;
    std::vector<double> value;
    col.reserve(I[n]);
    value.reserve(I[n]);
    std::vector<std::pair<int, double>> entries;
    for (int i = 0; i < n; i++) {
        entries.clear();
        for (int j = I[i]; j < I[i + 1]; j++)
            if (a[j] != 0)
                entries.emplace_back(J[j], a[j]);
        std::sort(entries.begin(), entries.end());
        for (auto p : entries) {
            col.push_back(p.first);
            value.push_back(p.second);
        }
        row[i + 1] = col.size();
    }
    int nz = row[n];
    std::ofstream f(getenv("CSR_OUT"), std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write((char *)&n, 4)
        .write((char *)&nz, 4)
        .write((char *)row.data(), 4LL * (n + 1))
        .write((char *)col.data(), 4LL * nz)
        .write((char *)value.data(), 8LL * nz)
        .write((char *)B.HostRead(), 8LL * n);
    f.close();
    std::cout << "CSR " << n << " " << nz << std::endl;
    return 0;
}
