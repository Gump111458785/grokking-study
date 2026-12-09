# 复现指南与结果汇总（REPRODUCE.md）

本仓库全部统计指标、审计报告与图表均由 `results/` 下的真实原始日志生成，原始 `results/summary.csv` 与 `results/e5_mechanism_metrics.json` 保持未篡改，所有新增审计与补充实验产出隔离保存在 `results/supplementary/`。

## 1. 一键审计与单元测试

```bash
# [S1] 纯 Python 标准库一键核验全部 90 组网格日志、E1/E5/E6 及异常标注（无需 PyTorch/Pandas）
python3 -m scripts.audit_all_runs

# [S2/S3] 计算三维泛化指标、q∈{0.90,0.95,0.99} 阈值敏感性与 6 组终态回落诊断表
python3 -m scripts.analyze_stability_and_thresh --no-plot

# 完整虚拟环境下运行全部单元测试与原始数字核验
.venv/bin/python -m pytest -v
.venv/bin/python -m scripts.verify_all_numbers
```

## 2. 一条命令复现全部图表（同时输出 PDF 和 PNG 至 `figures/`）

### 2.1 原始 E1–E6 图表

| 实验 | 图表文件 | 一条命令复现 |
| --- | --- | --- |
| **E1 基线学习曲线** | `figures/e1_baseline_curves.{pdf,png}` | `.venv/bin/python -m scripts.plot_e1_baseline` |
| **E2 权重衰减切片 (`frac=0.3`)** | `figures/e2_wd_slice.{pdf,png}` | `.venv/bin/python -m scripts.plot_e2_wd_slice` |
| **E3 训练比例切片 (`wd=1.0`)** | `figures/e3_frac_slice.{pdf,png}` | `.venv/bin/python -m scripts.plot_e3_frac_slice` |
| **E4 延迟 `Δ` 中位数相图** | `figures/e4_delta_heatmap.{pdf,png}` | `.venv/bin/python -m scripts.plot_e4_delta_heatmap` |
| **E4 Grokking 成功种子数热力图** | `figures/e4_grok_count_heatmap.{pdf,png}` | `.venv/bin/python -m scripts.plot_e4_grok_count_heatmap` |
| **E5 机制分析四曲线对照** | `figures/e5_mechanism_curves.{pdf,png}` | `.venv/bin/python -m scripts.plot_e5_mechanism_curves` |
| **E5 终态 Embedding 频谱对比** | `figures/e5_embedding_spectrum.{pdf,png}` | `.venv/bin/python -m scripts.plot_e5_embedding_spectrum` |
| **E6 模除法 vs 模加法对比** | `figures/e6_div_comparison.{pdf,png}` | `.venv/bin/python -m scripts.plot_e6_extension` |

### 2.2 新增 S2 / S3 / S6a 补充诊断图表

| 模块 | 图表文件 | 一条命令复现 |
| --- | --- | --- |
| **S2 终态测试准确率热力图** | `figures/s2_final_acc_heatmap.{pdf,png}` | `.venv/bin/python -m scripts.analyze_stability_and_thresh` |
| **S2 阈值敏感性与终态保持对比** | `figures/s2_threshold_sensitivity.{pdf,png}` | `.venv/bin/python -m scripts.analyze_stability_and_thresh` |
| **S3 6 组达标后终态回落轨迹** | `figures/s3_collapse_trajectories.{pdf,png}` | `.venv/bin/python -m scripts.analyze_stability_and_thresh` |
| **S6a Restricted / Excluded Loss** | `figures/s6a_restricted_excluded.{pdf,png}` | `.venv/bin/python -m scripts.eval_restricted_excluded --run-id baseline_wd1.0_frac0.3_s0` |

> 也可运行 `.venv/bin/python -m scripts.plot_supp_figures` 一次性生成所有已就绪的补充图表。

## 3. 训练与补充实验运行命令参考

### 3.1 原始 E1–E6 实验

```bash
# Phase 1: 基线 3 个种子（含对数间隔检查点保存）
for s in 0 1 2; do
  python -m src.train --config configs/baseline.yaml --seed $s --run-id baseline_wd1.0_frac0.3_s$s --save-log-checkpoints
done

# Phase 2: 90 次网格扫描（支持断点续跑与复用已完成基线）
python -m src.sweep --config configs/baseline.yaml --device cuda --workers 4 --log-ckpt-runs grid_wd0.0_frac0.3_s0

# Phase 4: 延伸实验（模除法 a ÷ b mod 97，3 个种子）
for s in 0 1 2; do
  python -m src.train --config configs/ext_op_div.yaml --seed $s --run-id ext_div_wd1.0_frac0.3_s$s --device cuda
done
```

### 3.2 新增 S4 / S5 / S6a / S6b 补充实验（推荐在 `cad-v1` RTX 4090 上运行）

```bash
# 预览全部 20 项补充训练任务（S4: 3 runs, S5: 3 runs, S6b: 14 runs）
python3 -m scripts.run_supplementary_exps --exp all --dry-run

# S4: CUDA 环境下复跑基线 3 种子并保存 40 个对数检查点（消除 MPS/CUDA 混杂，同时供 S6a 使用）
python -m scripts.run_supplementary_exps --exp s4 --device cuda --allow-resume

# S5: 针对极端崩塌样本 (wd=1.0, frac=0.7, s2) 运行 3 组反事实干预（Cosine LR / 低 LR / 梯度裁剪）
python -m scripts.run_supplementary_exps --exp s5 --device cuda --allow-resume

# S6a: 在 E5/S4 检查点上计算 Logits 层 2D DFT Restricted / Excluded Loss
python -m scripts.eval_restricted_excluded --runs-dir results/supplementary/runs --run-id s4_cuda_wd1.0_frac0.3_s0

# S6b: 低数据区 (frac=0.2) 补齐 wd=1.0 与 wd=3.0 至 10 种子并执行配对 Bootstrap + Wilcoxon 检验
python -m scripts.run_supplementary_exps --exp s6b --device cuda --allow-resume
python3 -m scripts.run_supplementary_exps --analyze-s6b
```

## 4. 全实验汇总结果表

### 4.1 E1 基线与 E6 延伸实验汇总（`wd = 1.0, train_frac = 0.3`）

| 实验 | 运算 | 种子 | `t_train` | `t_test` | `Δ` | 是否 grokking | 最终训练准确率 | 最终测试准确率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 基线 | `(a + b) mod 97` | 0 | 100 | 3200 | 3100 | `true` | 1.0000 | 1.0000 |
| E1 基线 | `(a + b) mod 97` | 1 | 100 | 3700 | 3600 | `true` | 1.0000 | 1.0000 |
| E1 基线 | `(a + b) mod 97` | 2 | 100 | 3300 | 3200 | `true` | 1.0000 | 1.0000 |
| E6 延伸 | `(a ÷ b) mod 97` | 0 | 100 | 5200 | 5100 | `true` | 0.9996 | 0.9991 |
| E6 延伸 | `(a ÷ b) mod 97` | 1 | 200 | 6100 | 5900 | `true` | 1.0000 | 1.0000 |
| E6 延伸 | `(a ÷ b) mod 97` | 2 | 100 | 4600 | 4500 | `true` | 1.0000 | 1.0000 |

### 4.2 E2–E4 相图网格汇总（90 次运行，完整明细见 `results/summary.csv`）

每格显示 `成功 grokking 种子数 / 3`（以及 `Δ` 中位数；当 ≥ 2 个种子在 100,000 步内未达到 99% 测试准确率时记为 `未 grok`）：

| `wd \ frac` | `0.2` | `0.3` | `0.4` | `0.5` | `0.6` | `0.7` |
| --- | --- | --- | --- | --- | --- | --- |
| **`3.0`** | 3/3 (`20,500`) | 3/3 (`900`) | 3/3 (`400`) | 3/3 (`300`) | 3/3 (`200`) | 3/3 (`200`) |
| **`1.0`** | 3/3 (`15,100`) | 3/3 (`3,200`) | 3/3 (`1,500`) | 3/3 (`1,000`) | 3/3 (`700`) | 3/3 (`700`) |
| **`0.3`** | 0/3 (`未 grok`) | 3/3 (`12,800`) | 3/3 (`6,000`) | 3/3 (`3,800`) | 3/3 (`2,600`) | 3/3 (`2,300`) |
| **`0.1`** | 0/3 (`未 grok`) | 3/3 (`45,700`) | 3/3 (`21,700`) | 3/3 (`13,400`) | 3/3 (`8,500`) | 3/3 (`7,300`) |
| **`0.0`** | 0/3 (`未 grok`) | 0/3 (`未 grok`) | 0/3 (`未 grok`) | 0/3 (`未 grok`) | 0/3 (`未 grok`) | 1/3 (`未 grok`) |

### 4.3 S1–S3 独立审计与三维稳定性摘要（输出见 `results/supplementary/`）

- **阈值敏感性与稳定性（90 组网格）**：首次达标 `q=0.90` 为 **70/90**，`q=0.95` 为 **68/90**，`q=0.99` 为 **67/90**；终态 `test_acc ≥ 0.99` 为 **61/90**；严格持续稳定达标（达标后最低 `≥ 0.95` 且终态 `≥ 0.99`）仅 **1/90**。
- **6 组达标后终态回落运行**（`grokked=True` 且 `final_test_acc < 0.99`）：
  1. `grid_cuda2_wd1.0_frac0.7_s2`：`t_test=900`，达标后最低 `0.1452 (@41,300)`，终态测试 `0.3078` / 训练 `0.3249`
  2. `grid_cuda2_wd3.0_frac0.4_s2`：`t_test=600`，达标后最低 `0.3222 (@78,500)`，终态测试 `0.7915` / 训练 `0.8106`
  3. `grid_cuda2_wd0.0_frac0.7_s0`：`t_test=69,300`，达标后最低 `0.8721 (@72,000)`，终态测试 `0.9625` / 训练 `1.0000`
  4. `grid_cuda2_wd1.0_frac0.7_s1`：`t_test=800`，达标后最低 `0.2228 (@89,500)`，终态测试 `0.9667` / 训练 `0.9695`
  5. `grid_cuda2_wd0.3_frac0.7_s0`：`t_test=2,500`，达标后最低 `0.2221 (@7,300)`，终态测试 `0.9773` / 训练 `0.9868`
  6. `grid_cuda2_wd3.0_frac0.6_s0`：`t_test=400`，达标后最低 `0.4067 (@64,400)`，终态测试 `0.9843` / 训练 `0.9880`
- **零延迟运行（`Δ = 0`）**：`grid_cuda2_wd3.0_frac0.4_s0`（`t_train = t_test = 700`，终态 `1.0000`）。
- **E5 重评估与原始日志差异定位**：`grid_cuda_wd0.0_frac0.3_s0` 原始日志终态为 `0.006529`（`43/6586`，CUDA），`e5_extract.py` CPU 重评估为 `0.006681`（`44/6586`，CPU），差异恰为 `+1/6586` 跨设备 `float32` 边界精度翻转。

### 4.4 E5 机制分析终态对比（`frac = 0.3, seed = 0, step = 100,000`）

| 对照组 | `t_train` | `t_test` | 初始/终态全局 L2 范数 | 初始/终态相对稀疏度 `S_5` | 初始/终态 Top-5 绝对范数和 | 终态 Top-5 频率 |
| --- | --- | --- | --- | --- | --- | --- |
| `wd = 1.0` (`baseline_wd1.0_frac0.3_s0`) | 100 | 3200 | `121.41 → 26.82` | `0.1107 → 0.4737` | `593.77 → 21.30` | `[4, 44, 13, 10, 41]` |
| `wd = 0.0` (`grid_cuda_wd0.0_frac0.3_s0`) | 100 | `null` | `121.41 → 2326.37` | `0.1107 → 0.1109` | — | `[44, 1, 36, 3, 11]` |
