# MFEM 接入 LinglongAMG

五个 MFEM 4.10 算例分别在双路 Xeon Silver 4210 和单张 NVIDIA A100 PCIe 40 GB 上求解同一份稀疏线性方程组。CPU 使用 HYPRE BoomerAMG，GPU 使用 LinglongAMG，两端均采用预条件共轭梯度法（PCG）。计入首次构建预条件器和一次完整 PCG 求解，五例的加速比为 **3.07×～15.57×**。

**并行配置**　MFEM 用 1 个 MPI 进程、1 个线程完成组装。HYPRE 用 1 个 MPI 进程、20 个 OpenMP 线程求解。GPU 端由独立程序调用一张 A100。整个流程没有多进程矩阵汇集步骤。

[适配层](adapter) · [五个算例与参数](examples/cases.tsv) · [性能与硬件汇总](reference-results/summary.csv) · [十条求解记录](reference-results/runs.csv)

## 性能结果

时间单位为毫秒。矩阵阶数和非零元数取自导出的 CSR 文件。合计时间为 setup 与 solve 之和，加速比为 CPU 合计耗时除以 GPU 合计耗时。表中各项均由原始数据计算后独立四舍五入。

| 算例 | 阶数 | 非零元数 | CPU setup | GPU setup | CPU solve | GPU solve | CPU 合计 | GPU 合计 | 合计加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [三维单位立方体泊松](examples/ex1p/main.cpp) | 274,625 | 6,563,781 | 803.58 | 282.47 | 248.61 | 59.97 | 1,052.19 | 342.44 | **3.07×** |
| [单位球面屏蔽泊松](examples/ex7p/main.cpp) | 393,218 | 3,538,946 | 173.84 | 58.15 | 258.85 | 18.97 | 432.70 | 77.13 | **5.61×** |
| [双孔板混合边界拉普拉斯](examples/ex27p/main.cpp) | 1,051,646 | 9,430,014 | 464.73 | 61.44 | 991.11 | 32.08 | 1,455.85 | 93.51 | **15.57×** |
| [斜切圆柱面各向异性扩散](examples/ex29p/main.cpp) | 1,050,624 | 9,410,560 | 480.96 | 75.09 | 1,201.86 | 40.29 | 1,682.82 | 115.38 | **14.58×** |
| [罗盘形分区变系数扩散](examples/ex39p/main.cpp) | 525,313 | 4,181,001 | 236.70 | 32.85 | 519.12 | 23.29 | 755.83 | 56.14 | **13.46×** |

以上数据来自作业 **427312**。原测试按清单顺序选取前五个矩阵超过 20 万阶、两端真实相对残差均不超过 10⁻⁸ 且 GPU 两阶段均快于 CPU 的算例。每例每端独立运行一次，未预热，未复用 AMG 层次。这组结果只描述入选五例的线性求解阶段。

- **setup** 包含首次构建预条件器的时间。CPU 计时覆盖 `HYPRE_ParCSRPCGSetup`，GPU 计时覆盖 `linglongamg_setup`。
- **solve** 包含 PCG 全部迭代及每步的 AMG V 循环。GPU 在每个计时区间的起点和终点同步。
- 网格生成、组装、文件读写、格式转换、显式主机与设备传输、句柄创建、解回传及独立残差核验均在计时区间之外。

## 如何接入

1. **组装与导出**　各算例在 `FormLinearSystem` 处理本质边界条件后调用 [export_system](adapter/export.hpp)。单进程下，HypreParMatrix 的本地对角块包含完整矩阵。导出器逐行剔除显式零元，按列号排序，将矩阵和右端项一起写入 `CSR_OUT` 指定的文件。MPI 进程数大于 1 时，导出器返回 3。
2. **选择求解后端**　[驱动程序](adapter/benchmark.cpp)从同一文件读取矩阵和右端项。[CPU 适配层](adapter/hypre.hpp)在 `MPI_COMM_SELF` 上构造 HYPRE 矩阵和向量，为 PCG 设置 BoomerAMG 预条件器。[GPU 适配层](adapter/linglongamg.hpp)将 CSR 数组上传至显存，调用 `linglongamg_read_csr` 创建矩阵描述符，按 [pcg.json](examples/pcg.json) 创建求解器，再调用 `linglongamg_setup` 和 `linglongamg_solve`。
3. **核验数值解**　GPU 端调用 `linglongamg_get_solve_info` 获取收敛状态、迭代次数和报告残差，并将解传回主机。两端均由 [Data::residual](adapter/base.hpp) 使用原始矩阵和右端项独立计算 ‖b − Ax‖₂ / ‖b‖₂。十次求解的最大真实相对残差为 9.803 × 10⁻⁹。

[summary.csv](reference-results/summary.csv) 按算例列出硬件、进程数、线程数、迭代次数、分阶段耗时和加速比。[runs.csv](reference-results/runs.csv) 保留各后端的原始计时、求解器报告残差（`reported`）、独立核验残差（`true_residual`）及输入文件的 SHA-256。

每个 CSR 二进制文件依次存放两个 32 位整数（阶数 n 和非零元数 `nnz`）、n + 1 个行指针、`nnz` 个列号、`nnz` 个 FP64 系数及 n 个 FP64 右端项。行指针和列号均为 32 位整数，索引从 0 开始，参考环境为小端 Linux x86-64。

## 算例与输入

五例均采用一阶连续有限元。[cases.tsv](examples/cases.tsv) 每行给出算例编号、名称和完整运行参数。下表中的网格文件可直接使用，其余三个网格由算例生成。

| 源码 | 模型与离散设置 |
| --- | --- |
| [ex1p](examples/ex1p/main.cpp) | 从 [inline-hex.mesh](examples/ex1p/inline-hex.mesh) 加密得到 64 × 64 × 64 个六面体单元。单位立方体内源项为 1，六个面上取齐次 Dirichlet 条件。 |
| [ex7p](examples/ex7p/main.cpp) | 单位球面上求解屏蔽泊松方程。源项为 7xy，解析解为 u = xy。 |
| [ex27p](examples/ex27p/main.cpp) | 双孔板左右周期相接，孔壁及上下边缘分别施加 Dirichlet、Neumann 或 Robin 条件。串行加密 3 次，构造并行网格后再加密 5 次。 |
| [ex29p](examples/ex29p/main.cpp) | 通过三阶几何映射描述斜切圆柱面，用扩散张量刻画各向异性。串行加密 3 次，构造并行网格后再加密 6 次。 |
| [ex39p](examples/ex39p/main.cpp) | 按 [compass.msh](examples/ex39p/compass.msh) 中的分区设置扩散系数，源项施加在 `Rose Even` 区。并行网格的均匀加密次数从上游的 2 次改为 4 次。 |

## 构建与运行

使用 C++17、支持 MPI 的 MFEM 4.10、METIS、HYPRE 3.2.1、CUDA Runtime 和 LinglongAMG 26.49。两端均用 FP64、32 位 CSR 索引、零初值、PCG 相对容差 10⁻⁸、最多 500 步。两端均设置 PMIS 粗化、强连接阈值 0.25、L1-Jacobi 平滑和一次 V 循环。前、后及最粗层均平滑两次。

下列 Bash 命令从本目录运行。先将 `MFEM_ROOT`、`HYPRE_ROOT` 和 `METIS_ROOT` 指向兼容的安装目录，`HYPRE_OMP_ROOT` 指向 CPU 对照使用的 OpenMP 版 HYPRE。MFEM 组装程序和 CPU 求解程序各自使用与所链接库匹配的 MPI 编译器。将 `CUDA_HOME` 指向 CUDA 安装目录，`LL_DIR` 指向含有 linglongamg.h 和 liblinglongamg 的 SDK 目录。请提前配置动态库搜索路径及 SDK 授权。

### 1. 组装并导出五个系统

~~~bash
set -euo pipefail
mkdir -p build inputs runs
while IFS=$'\t' read -r id name args; do
    [[ "$id" == "case" ]] && continue
    mpicxx -std=c++17 -O2 -Iadapter -I"$MFEM_ROOT/include" \
        -I"$HYPRE_ROOT/include" -I"$METIS_ROOT/include" \
        "examples/$id/main.cpp" -L"$MFEM_ROOT/lib" -lmfem \
        -L"$HYPRE_ROOT/lib" -lHYPRE -o "build/$id"
    read -r -a flags <<< "$args"
    OMP_NUM_THREADS=1 CSR_OUT="inputs/$id.csr" "build/$id" "${flags[@]}"
done < examples/cases.tsv
~~~

### 2. 构建两个求解程序

~~~bash
mpicxx -std=c++17 -O3 -march=x86-64-v3 -fopenmp -Iadapter \
    -I"$HYPRE_OMP_ROOT/include" adapter/benchmark.cpp \
    -L"$HYPRE_OMP_ROOT/lib" -Wl,-rpath,"$HYPRE_OMP_ROOT/lib" \
    -lHYPRE -o build/hypre

c++ -std=c++17 -O3 -march=x86-64-v3 -fopenmp -Iadapter \
    -DLINGLONGAMG -DGPU -I"$LL_DIR" -I"$CUDA_HOME/include" \
    adapter/benchmark.cpp -L"$LL_DIR" -llinglongamg \
    -L"$CUDA_HOME/lib64" -lcudart -o build/linglong
~~~

### 3. 对同一份输入分别求解

参考作业将两个程序绑定到同一组 20 个物理核。先设置 `CORES` 为本机分配的 CPU 编号列表，每个物理核取一个硬件线程，例如在 CPU 0 到 19 分属不同物理核时可用 `export CORES=0-19`。程序检查第一张可见 GPU 的型号是否为 A100。两个后端分别启动一次，每次传入 CSR 文件、结果 CSV、配置文件和运行编号。CPU 的 AMG 设置来自环境变量，GPU 的设置来自 JSON。

~~~bash
export OMP_NUM_THREADS=20 OMP_DYNAMIC=FALSE OMP_PROC_BIND=true OMP_PLACES=threads
export OPENBLAS_NUM_THREADS=1 STRENGTH=0.25 COARSE_SIZE=8
export SMOOTH=2 COARSE_SWEEPS=2 WEIGHT=1 CUDA_MODULE_LOADING=EAGER
while IFS=$'\t' read -r id name args; do
    [[ "$id" == "case" ]] && continue
    for backend in hypre linglong; do
        taskset -c "$CORES" "build/$backend" "inputs/$id.csr" \
            "runs/$id-$backend.csv" examples/pcg.json 1
    done
done < examples/cases.tsv
~~~

可用 `sha256sum` 对照 [runs.csv](reference-results/runs.csv) 中的 `csr_sha256`。若换用其他软件版本或构建参数，先比较矩阵阶数、非零元数和真实残差，再对比耗时。

## 来源与许可

五个导出程序改自 [MFEM 4.10 并行示例](https://github.com/mfem/mfem/tree/v4.10/examples)，保留组装逻辑，移除了导出后不再执行的求解及可视化代码。两个网格来自同版本的 [data 目录](https://github.com/mfem/mfem/tree/v4.10/data)。随附 [MFEM BSD 3-Clause 许可](licenses/MFEM-LICENSE.txt)和 [NOTICE](licenses/MFEM-NOTICE.txt)。LinglongAMG SDK 与授权需从[解得科技](https://store.solved-tech.com/)另行获取。
