# 来源与许可

- Firedrake 上游锁定为 `upstream.lock.json` 中的 2026.10.0 提交及源码归档。`upstream/` 的三份示例文本与 `licenses/Firedrake-LICENSE.txt` 均从该归档逐字核对，受上游许可约束。
- `examples/generate_system.py` 及 `examples/p1_strip.py` 的后三例基于 Firedrake 官方示例调整模型与网格，按 LGPL-3.0-or-later 提供；第一例由实际测试脚本重建，不能声称重现未提供的历史原脚本。改变网格、单元或右端项的内容均在 `examples/cases.json` 和 README 中标明。
- `adapter/` 与原生基准入口由实际使用的应用侧适配源码整理，新增适配、导出、运行与核验工具使用 `licenses/Adapter-LICENSE.txt`。它们通过公开接口调用 Firedrake、HYPRE 与 LinglongAMG，不复制 SDK 实现。
- LinglongAMG SDK、头文件、动态库及设备授权受其交付许可约束，须单独获取，本包不分发。
- HYPRE、PETSc、MPI、CUDA 由用户独立安装，遵循各自许可。本包不附带其二进制或修改其源码。
- `reference-results/` 仅包含本文四例的数值测量 CSV；其他实验、旧版本数据、硬件日志及授权信息不随包发布。
- `source-manifest.json` 校验发布文件，`upstream.lock.json` 校验上游身份。二者都不能替代对运行结果真实残差的验收。
