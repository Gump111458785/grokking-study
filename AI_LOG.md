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

## 2026-12-02 · Phase 1：基线复现（E1）

- **做了什么**：
  1. 在 MPS 后端运行基线配置（`wd = 1.0`，`train_frac = 0.3`，`max_steps = 100,000`，`float32`）的 3 个种子（`seed = 0, 1, 2`），同时按对数间隔各保存了 40 个检查点（含 `step 0` 和 `final.pt` 共 41 个文件）供后续 Phase 3 使用。
  2. 核对 3 组 `metrics.jsonl` 日志完整性（各 1001 行，无 NaN）并计算延迟指标 `t_train`、`t_test`、`Δ`。
  3. 编写统一样式模块 [scripts/common_plot.py](scripts/common_plot.py) 与独立绘图脚本 [scripts/plot_e1_baseline.py](scripts/plot_e1_baseline.py)，生成并检查 [figures/e1_baseline_curves.pdf](figures/e1_baseline_curves.pdf) 与 [figures/e1_baseline_curves.png](figures/e1_baseline_curves.png)。
  4. 验证 `src/sweep.py --dry-run` 已自动识别并复用 Phase 1 完成的 3 次基线运行（`reused/skipped=3, pending=87`）。
- **遇到的问题及解决方式**：
  1. **Matplotlib 负号字形缺失**：`Hiragino Sans GB` 缺少 Unicode 负号 `\u2212`，导致对数纵轴刻度出现 `10^{¤1}` 占位符。将 [scripts/common_plot.py](scripts/common_plot.py) 首选字体调整为 `PingFang HK`（同时配置 `mathtext.fontset: dejavusans` 与 `MPLCONFIGDIR` 导入顺序）并重新生成图表，检查确认负号与中文均显示正常。
  2. **MPS 多进程并发吞吐下降**：3 个 MPS 进程同时运行时单进程耗时从单卡独占的 `29.36 ms/step` 降至 `135.3–139.3 ms/step`（3 进程合计吞吐反而不如单进程串行调度），已记录到后续 Phase 2 调度评估中。
- **你是否修改或否决了 Agent 的方案 / 需要决定的事项**：
  - 待检查点 1 确认：三组基线均在 3200–3700 步发生测试准确率跃升，请确认是否通过检查点 1 并进入 Phase 2（或决定 Phase 2 90 次运行是在本机运行还是迁移至 CUDA 服务器运行）。
