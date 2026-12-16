# Firedrake 接入 LinglongAMG

本包提供 Firedrake 2026.10.0 的 Python／C++ 适配层、四个有限元算例及三条独立基准路线。Firedrake 组装显式矩阵，`LinglongAMGSolver` 提取 PETSc AIJ 数据，经公开 C 接口交由 LinglongAMG 求解，再将结果写回 Firedrake `Function`。

适用范围为 **Linux x86-64、单 MPI 进程、FP64、32 位标量 CSR、单 GPU**。本接口不注册为通用 PETSc PC/KSP，也不提供多 MPI 进程或矩阵自由求解支持。改变矩阵后必须重建求解器；矩阵固定时接口允许处理不同右端项，但本包性能基准每遍独立建层，**不使用复用能力**。

| 目录／文件 | 内容 |
| --- | --- |
| `adapter/` | 实际应用侧适配接口、GPU 缓冲区和 HYPRE 对照实现 |
| `benchmarks/` | 一次 Setup 和一次完整 Solve 的原生基准入口 |
| `examples/` | 四例定义、锁定配置、矩阵组装与应用端调用示例 |
| `scripts/` | 通用构建、CSR 导出、运行、来源与结果校验 |
| `reference-results/` | 四例原始测量与汇总数据；不含旧实验或其他算例 |
| `upstream.lock.json` | Firedrake 版本、提交、源码归档及上游文件校验值 |
| `source-manifest.json` | 本包发布文件身份清单 |
| `licenses/`、`upstream/` | 上游许可、适配工具许可及三份原始示例文本 |

## 环境与上游来源

使用 Python 3.12+、NumPy、SciPy、Firedrake **2026.10.0**（参考 PETSc 3.26.0）、Bash、C++17 编译器。CPU 对照需要启用 OpenMP 的 HYPRE **3.2.1** 与其兼容的 MPI；GPU 对照还需要启用 CUDA 的 HYPRE 3.2.1。HYPRE 须使用实数双精度和 32 位全局／局部索引，编译时有静态检查。

GPU 适配使用 **LinglongAMG 26.49**、与 SDK 匹配的 CUDA Toolkit 和有效的设备授权。SDK 头文件、动态库与许可证需从[解得科技商城](https://store.solved-tech.com/)单独获取，不随仓库分发。必须按 SDK 交付说明配置设备授权；GPU 路线使用进程可见的设备 0，可通过调度器或 `CUDA_VISIBLE_DEVICES` 选择设备。

先按 [Firedrake 官方安装说明](https://www.firedrakeproject.org/install.html)准备锁定版本及兼容依赖。这里不自动替换用户的 Python、MPI 或 CUDA 环境。所有命令从本包根目录执行：

```bash
python3 scripts/verify-package.py
python3 scripts/prepare-source.py --output work/firedrake-source
# 离线时加 --archive /path/to/firedrake-2026.10.0.tar.gz

source /path/to/firedrake-env.sh
export PYTHON=/path/to/firedrake-env/bin/python
export CXX=/path/to/g++
export MPICXX=/path/to/compatible-mpi/bin/mpicxx
export CUDA_HOME=/path/to/cuda
export LINGLONGAMG_ROOT=/path/to/LinglongAMG-26.49
export HYPRE_CPU_ROOT=/path/to/hypre-3.2.1-openmp
export HYPRE_GPU_ROOT=/path/to/hypre-3.2.1-cuda
bash scripts/build-adapter.sh all
```

构建输出位于 `work/build/`。`adapter` 模式仅构建 LinglongAMG 共享库与其原生基准程序；`cpu` 模式只构建 HYPRE CPU 程序，无需 SDK 或 CUDA。自定义输出位置使用 `FIREDRAKE_ADAPTER_BUILD_DIR`；Python 接口用 `FIREDRAKE_LINGLONGAMG_LIBRARY` 指定共享库，或默认读取 `work/build/firedrake_linglongamg.so`。`LINGLONGAMG_CONFIG` 可覆盖应用端 JSON 配置。

`CUDA_LIB_DIR` 可覆盖 CUDA 的 `lib64`。MPI、HYPRE、CUDA 与 SDK 的构建 ABI 应相容；按各依赖安装说明配置动态库搜索路径。新增适配代码不修改 Firedrake 或 HYPRE 的安装。

## 四个算例

| 文件标识 | 模型与改动 | 目标网格／单元 | 未知量／非零元 |
| --- | --- | --- | --- |
| `heated2d_1024_rebuilt` | 偏心高斯初温、零边界、扩散系数 1；后向欧拉一步，dt=0.01 | 1024×1024，Q1 | 1,050,625／9,410,585 |
| `poisson2d_p2_512` | 源项 sin(πx)sin(2πy)，左边界 u=2；求解 w=u−2 | 512×512，P2 | 1,050,625／12,053,501 |
| `poisson3d_stretched` | 全零边界，固定种子 20261214 的离散均匀随机右端项，单元长宽比 6 | 192×192×32，Q1 | 1,229,217／29,768,037 |
| `poisson2d_p1_3072` | 官方几何多重网格示例的泊松方程与源项，四边零值；分条组装 | 3072×3072，P1 | 9,443,329／47,155,209 |

第一例按历史名称重建，未找到原始脚本，**不代表历史算例复现**。后三例参考随包 `upstream/` 中的 Firedrake 官方示例，放大网格并统一显式组装，不沿用原例的矩阵自由或快速对角化求解器。拉伸网格例的随机量直接施加于离散右端项，不应解释成连续、均匀体源。P2 例验收 w 的方程后，再通过 u=w+2 恢复原变量。

新增 P1 例保留源项 `−0.5π²[4cos(πx)−5cos(πx/2)+2]sin(πy)`，直接积分 `f*v*dx`，不把源项先插值到 P1 空间。`examples/p1_strip.py` 对 3072×3072 网格按 96 行一条组装，使用 `i+(n+1)j` 的节点序号合并共享行，并施加零边界，以减少 Firedrake 网格常驻内存；小规模为 96×96、每条 12 行。导出的目标 CSR 与新增正式测量使用相同排序；正式测量输入的 SHA-256 为 `2854bd2eb4d390b1b89c5493c715033a2aa83bed4b8c43ecc41e22ab518a93ec`。重新组装的浮点结果可能存在末位差异，文件哈希因此可能不同；本次验证矩阵结构与数值完全一致，右端项最大绝对差为 6.36e-22。每次新导出都会生成自己的 SHA-256 清单，后端只读取并核验该次共同输入。

小网格只检查接口与流程，不能作为目标矩阵性能结果。先在足够内存的计算资源中组装；目标规模建议为生成和运行准备 16～32 GB 或更多内存，实际需求随环境变化：

```bash
for case in heated2d_1024_rebuilt poisson2d_p2_512 poisson3d_stretched poisson2d_p1_3072; do
  "$PYTHON" examples/generate_system.py "$case" --small --output work/systems-small
done
"$PYTHON" scripts/export-inputs.py --systems-dir work/systems-small --output work/inputs-small
```

目标规模去掉 `--small`，另用 `work/systems-target` 和 `work/inputs-target`。目标生成会核对矩阵阶数与非零元数。导出时检查实数、有限值、索引范围和方阵尺寸；生成清单记录每份共享 CSR 的 SHA-256。所有后端读取同一文件，运行前再次校验，禁止把小网格与目标网格混合汇总。

## 调用 Firedrake 适配接口

已组装矩阵并处理好右端项边界条件后：

```python
from firedrake_linglongamg import LinglongAMGSolver
with LinglongAMGSolver(A) as solver:
    solver.solve(b, u)  # b: assembled Cofunction; u: Function on the same space
```

将 `adapter/` 加入 `PYTHONPATH`。完整的应用端小网格示例会独立计算原系统残差并保存 VTK 场：

```bash
export PYTHONPATH="$PWD/adapter${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" examples/solve_firedrake.py --case heated2d_1024_rebuilt --output runs/adapter-small
# --target 切换到目标规模；输出目录必须尚不存在。
```

新增 P1 例的应用端示例直接创建完整 Firedrake 网格；建议先运行小网格。`--target` 对近千万未知量的完整网格需要更多内存，应按资源情况单独评估。其零边界解不加常数；只有 P2 例恢复 `u=w+2`。分条组装用于独立基准输入，不冒充一个完整 Firedrake Function。

`examples/solve_firedrake.py` 展示从组装到解回写的实际接口；下节基准则将已经组装的输入导出后独立求解。两条流程不应混同为完整仿真计时。

## 三条基准路线

- `hypre_cpu`：FGMRES(30) + BoomerAMG，参考使用 20 个物理核。
- `hypre_gpu`：FGMRES(30) + BoomerAMG，参考使用一张 A100 PCIe 40 GB。
- `linglongamg`：FGMRES(30) + AMG，同型号单张 A100。

统一 FP64、零初值、相对容差 1e−8、绝对容差 0、迭代上限 500。AMG 为 V 循环、PMIS、强连接阈值 0.5、最多 50 层、粗层阈值 8、插值每行最多 4 项；L1-Jacobi 权重 1，前／后／最粗层各 6 次。不同库内部实现仍可能不同，公开参数一致不代表所有细节相同。

在调度器已分配的 CPU/GPU 资源内运行：

```bash
"$PYTHON" scripts/run-benchmarks.py --input-dir work/inputs-small --output runs/small-all --threads 20
"$PYTHON" scripts/verify-results.py runs/small-all

# 只验证 CPU 路线，按实际可用的物理核数调整：
"$PYTHON" scripts/run-benchmarks.py --input-dir work/inputs-small --output runs/small-cpu --backends hypre_cpu --threads 1
```

`--cases` 和 `--backends` 可限制运行范围；自定义构建目录使用 `--build-dir`。输出目录必须尚不存在。运行器在当前 CPU 亲和性内选择不同物理核，CPU 后端绑定指定线程数，两个 GPU 后端各用一个主机线程。每个组合独立启动进程，不预热、不剔除首遍、不复用 AMG 层次。四例、三后端共 24 个独立进程。

通用 Slurm 入口不硬编码本集群分区或节点：

```bash
export FIREDRAKE_BUNDLE="$PWD"
sbatch --partition=your-gpu-partition --gres=gpu:1 --cpus-per-task=20 --mem=32G \
  scripts/run-case.sbatch --input-dir "$PWD/work/inputs-target" --output "$PWD/runs/target" --threads 20
```

每次进程输出 Setup、Solve、迭代数和原始方程真实相对残差。运行结果校验器要求进程独立、组合完整、有限正耗时、1～500 步且真实相对残差不超过 1e−8，拒绝缺失／重复结果、后端失败与不完整运行，随后生成 `runs.csv`、`summary.csv`。**Solve 是一次线性求解中全部外层迭代的累计耗时，不是单次迭代时间。**

## 参考结果与计时边界

`reference-results/` 保存前三例 2026-12-14 及新增 P1 例 2026-12-16 的正式记录，共 21 次求解、12 组统计，保留作业号、进程标识及各次耗时用于追溯。P1 来源作业为 399185；未测字段留空，校验器按 `cases.json` 的测次配置检查完整性。新复测写入用户指定的 `runs/`，不覆盖冻结参考 CSV。

```bash
"$PYTHON" scripts/verify-results.py --reference
"$PYTHON" tests/test_package.py
"$PYTHON" tests/test_p1_assembly.py  # 在锁定的 Firedrake 环境中检查分条/完整组装一致性
```

四例所列 LinglongAMG Full 为 135.12～1,026.93 ms，相对 20 核 HYPRE CPU 为 7.38～14.77 倍，相对同卡 HYPRE GPU 为 1.46～1.70 倍。P1 的 CPU、HYPRE GPU、LinglongAMG Full 分别为 15,166.21、1,731.46、1,026.93 ms，对应 14.77 倍和 1.69 倍加速。四例各计一次的合计耗时为 20.231、2.519、1.530 秒，合计加速比为 13.22 倍和 1.65 倍，不代表完整仿真加速或长期稳定性。

Setup 计原生预条件器构建，Solve 计原生外层迭代及预条件器应用，Full=Setup+Solve。GPU 在计时前后同步，调用内首次初始化保留。启动、装配、文件读取、CSR 上传、句柄／描述符创建、查询、下载、结果回写与独立残差验证均在两段计时之外；不是整个仿真流程耗时。本次测试不据此声称长期稳定性。

许可与派生来源见 [LICENSE-NOTICE.md](LICENSE-NOTICE.md)。仓库不包含 SDK、授权材料、编译产物、完整 Firedrake 源码或大型矩阵；矩阵和运行结果由用户本地生成。
