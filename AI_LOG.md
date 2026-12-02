# AI 工作日志（AI_LOG.md）

> 按阶段记录 Agent 的执行情况、遇到的问题与解决方式，以及你的确认/修正记录。

## 2026-12-02 · Phase 0：环境与骨架

- **做了什么**：
  1. 将计划书导出保存为项目根目录 [PLAN.md](PLAN.md)。
  2. 在开工前核对 `PLAN.md` 潜在遗漏与环境差异，并向你确认了 4 项技术细节（Apple M5 本机运行、`Pre-LN + GELU + bias + 独立输出头`、`AdamW` 对全参数做 weight decay、种子 `[0, 1, 2]` 及细节约定），将约定记入 [NOTES.md](NOTES.md)。
  3. 搭建仓库骨架：`configs/`、`src/data.py`、`src/model.py`、`src/train.py`、`src/sweep.py`、`src/analysis/metrics.py`、`src/analysis/fourier.py`、`tests/`、`scripts/`、`results/`、`figures/`。
  4. 建立 `.venv` 虚拟环境并安装 PyTorch 2.8.0 等依赖，记录软硬件环境至 [ENV.md](ENV.md)。
  5. 编写并运行 14 项单元测试（全部通过），完成 `cpu` 与 `mps` 两种后端的 2000 步冒烟测试及耗时基准评估，验证 `sweep.py --dry-run`（90 次运行网格）。
- **遇到的问题及解决方式**：
  1. **Python 3.11 外部路径受限**：初次用 `uv` 链接外部 Python 3.11 创建 `.venv` 时在受限终端内触发 `operation not permitted`。改为基于系统 `/usr/bin/python3`（3.9.6）重建 `.venv` 并重新安装依赖后解决，常规测试和训练脚本均可在受限环境下直接运行。
  2. **MPS 不支持 `float64` 报错**：首次在 `mps` 上跑冒烟测试（`smoke_mps_s0`）时，`compute_param_l2_norm` 中 `param.detach().to(torch.float64)` 触发 `TypeError`。已修改为先在设备上按 `float32` 计算每层平方和标量再在 Python `float` 中累加求和，保留原失败目录 `smoke_mps_s0` 不删除，使用新 ID `smoke_mps_s0_r2` 重跑成功（29.36 ms/step，较 CPU 的 133.18 ms/step 快约 4.5 倍）。
- **你是否修改或否决了 Agent 的方案 / 需要决定的事项**：
  - 开工前由你拍板确认了 4 项 `PLAN.md` 未指定的架构与实现细节。
  - 待检查点 0 确认：是否进入 Phase 1（按 MPS 跑 3 个基线种子，每个 100,000 步）。
