#pragma once
#include <chrono>
#include <vector>
#include <string>
#include <stdexcept>
#include <cmath>
#include <fstream>
#include <numeric>
#include <iomanip>
#include <algorithm>
using std::vector;
using std::string;
inline void check(int rc, const char *name) {
    if (rc)
        throw std::runtime_error(string(name) + " code=" + std::to_string(rc));
}
#define OK(f) check((int)(f), #f)
#ifdef GPU
#include <cuda_runtime_api.h>
inline void sync_device() { OK(cudaDeviceSynchronize()); }
#else
inline void sync_device() {}
#endif
template <typename F> double elapsed(F f) {
    using clock = std::chrono::steady_clock;
    sync_device();
    auto start = clock::now();
    f();
    sync_device();
    return std::chrono::duration<double, std::milli>(clock::now() - start).count();
}
template <class T> struct Buffer {
    T *p = nullptr;
    size_t bytes;
    Buffer(const T *src, size_t n) : bytes(n * sizeof(T)) {
#ifdef GPU
        OK(cudaMalloc((void **)&p, bytes));
        OK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
#else
        p = new T[n];
        std::copy_n(src, n, p);
#endif
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() {
#ifdef GPU
        cudaFree(p);
#else
        delete[] p;
#endif
    }
    void download(T *out) {
#ifdef GPU
        OK(cudaMemcpy(out, p, bytes, cudaMemcpyDeviceToHost));
#else
        std::copy_n(p, bytes / sizeof(T), out);
#endif
    }
};
struct Data {
    int n = 0, nz = 0;
    vector<int> ptr, col;
    vector<double> a, b, x;
    explicit Data(const char *file) {
        std::ifstream f(file, std::ios::binary | std::ios::ate);
        auto len = f.tellg();
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f.seekg(0);
        f.read((char *)&n, 4);
        f.read((char *)&nz, 4);
        if (n < 1 || nz < 1 || len != 12LL + 12LL * (n + nz))
            throw std::runtime_error("CSR size");
        ptr.resize(n + 1);
        col.resize(nz);
        a.resize(nz);
        b.resize(n);
        x.resize(n);
        f.read((char *)ptr.data(), 4LL * (n + 1));
        f.read((char *)col.data(), 4LL * nz);
        f.read((char *)a.data(), 8LL * nz);
        f.read((char *)b.data(), 8LL * n);
        if (ptr.front() != 0 || ptr.back() != nz || !std::is_sorted(ptr.begin(), ptr.end()) ||
            std::any_of(col.begin(), col.end(), [&](int j) { return j < 0 || j >= n; }))
            throw std::runtime_error("bad CSR");
    }
    double residual() {
        double rr = 0, bb = 0;
        for (int i = 0; i < n; ++i) {
            double y = 0;
            for (int j = ptr[i]; j < ptr[i + 1]; ++j)
                y += a[j] * x[col[j]];
            rr += (b[i] - y) * (b[i] - y);
            bb += b[i] * b[i];
        }
        return std::sqrt(rr / bb);
    }
};
struct Sample {
    double ms = 0, reported = 0;
    int it = 0;
    bool converged = true;
};
