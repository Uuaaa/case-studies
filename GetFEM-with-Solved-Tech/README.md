# PanguLU 接入 GetFEM

GetFEM 5.5 在三维六面体网格上装配有限元方程。适配器将双精度实矩阵和单个右端项交给 PanguLU 26.50（CUDA 12.9），以 ND-L0 重排和通用 LU 求解。解写回 GetFEM 的变量 `u`，可在 ParaView 中查看完整的三维场。

## 三个案例

三个模型均由 GetFEM 的三线性 Q1 单元新建。几何、载荷和物性使用模型单位，所有外边界均为自然边界。下表给出完整存储矩阵的规模。

| 案例 | 网格单元数（x × y × z） | 阶数 | 存储非零元 | 场量 |
|---|---|---:|---:|---|
| `elastic-layer` | 290 × 192 × 5 | 1,010,934 | 66,036,356 | 三维位移，顶面单独输出竖向分量 |
| `acoustic-flat` | 800 × 250 × 4 | 1,005,255 | 23,440,963 | 刚壁声腔的实值频域声压 |
| `aquifer-layer` | 512 × 384 × 5 | 1,185,030 | 28,354,576 | 封闭承压层在分布补给下的水头增量 |

每个 `cases/<案例名>/model.txt` 都是独立的案例入口。七行依次是各方向的单元数、几何长度、未知量分量数、双线性弱式、载荷弱式、输出场名和参考体积均值。弹性层采用各向同性小应变弹性和分布式弹性支承，沿 x 改变竖向体载荷。声腔使用实系数 Helmholtz 方程和偏心高斯声源。含水层的水平方向渗透系数与竖向不同，包含储水项，补给强度沿 x 周期变化。

## 构建

在 Linux 上准备 C++17、带 OpenMP 的编译器、可用的 GetFEM 5.5 安装、CUDA 12.9 运行库及已单独授权的 PanguLU 26.50 SDK。GetFEM 安装使用的 BLAS、SuperLU 等依赖应能被编译器和动态链接器找到。若依赖不在默认路径，可通过 `LIBRARY_PATH`（构建时）和 `LD_LIBRARY_PATH`（运行时）补充目录。保留 SDK 安装说明要求的授权配置。

```bash
export GETFEM_CONFIG=/opt/getfem/bin/getfem-config
export PANGULU_ROOT=/opt/pangulu
export CUDA_HOME=/usr/local/cuda-12.9
scripts/build.sh
```

脚本支持 `CXX`、`BUILD_DIR` 和自定义的 `CUDA_INCLUDE`、`CUDA_LIB`。完整包中的上游源码位于 `vendor/getfem-5.5/`。轻量包可执行 `scripts/prepare-source.sh` 或 `scripts/prepare-source.sh /path/to/getfem-5.5.tar.gz`，校验并解包上游发行版。需要从源码安装 GetFEM 时，参照其中的 `INSTALL` 完成安装，再执行上述构建命令。

## 运行与查看场

在分配了单张 GPU 的节点上执行。测试环境为 A100 PCIe 40 GB，40 个主机线程。案例每次从网格开始装配，应为模型、矩阵和三维输出预留足够主存及磁盘空间。每次传入新的输出目录。

```bash
export OMP_NUM_THREADS=40
scripts/run-case.sh elastic-layer runs/elastic-layer
scripts/run-case.sh acoustic-flat runs/acoustic-flat
scripts/run-case.sh aquifer-layer runs/aquifer-layer
```

`run.log` 列出矩阵阶数和非零元数，分别记录同步后的分析、数值分解和一次回代时间，并报告原方程的相对残差 ‖Ax−b‖₂/‖b‖₂。通过 10⁻⁸ 的残差检查后，GetFEM 输出 `field.vtk` 和制表符分隔的 `surface.tsv`。用 ParaView 打开 VTK，分别选择 `displacement` 的 Z 分量、`pressure` 或 `head_increment`。表格包含每个顶面节点的 x、y 坐标及对应的场值。代码还按 Q1 节点积分权重复核体积均值。用常数作为检验函数，梯度项消失，可从载荷的体积平均与零阶项系数得到竖向位移 2.5、声压 −0.0234239319084、水头增量 5 三个参考值，相对容差为 10⁻⁶。

## 接入路径

1. `adapter/getfem_case.cc` 读取案例弱式，组装 `model.real_tangent_matrix()` 和 `model.real_rhs()`，通过 Gmm++ 将矩阵整理为 CSC。
2. `adapter/pangulu_solver.cc` 的 `solve_csc()` 准备 64 位列偏移、32 位行索引和双精度系数，创建 PanguLU 稀疏矩阵及设备向量，通过 `pangulu_execute()` 依次执行分析、LU 分解、回代。解传回主机后按完整原矩阵计算残差。
3. `adapter/getfem_case.cc` 把解写回有限元变量并导出节点场。本包直接在内存中传递矩阵。四方法对比测试为共享同一输入，先将装配好的系统导出，再由各求解器独立读入。两条路径使用相同的弱式、网格、重排配置和求解阶段。
