# 复现指南与结果汇总（REPRODUCE.md）

本仓库全部图表和统计指标均由 `results/` 下的真实运行日志生成，可通过以下单条命令复现。

## 1. 环境与单元测试

```bash
# 本地 macOS 虚拟环境测试（需先完成 .venv 安装）
.venv/bin/python -m pytest -v

# 独立核对 summary.csv、E5 检查点与 E6 日志的全部关键数字
.venv/bin/python -m scripts.verify_all_numbers
```

## 2. 一条命令复现每张图（均同时输出 PDF 和 PNG 至 `figures/`）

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

> 若需从 39 个对数间隔检查点重新提取 E5 傅里叶稀疏度与频谱数据（生成 `results/e5_mechanism_metrics.json`）：
> ```bash
> .venv/bin/python -m src.analysis.e5_extract
> ```

## 3. 实验运行命令参考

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

### 4.3 E5 机制分析终态对比（`frac = 0.3, seed = 0, step = 100,000`）

| 对照组 | `t_train` | `t_test` | 初始参数 L2 范数 | 终态参数 L2 范数 | 初始傅里叶稀疏度 | 终态傅里叶稀疏度 | 终态 Top-5 频率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wd = 1.0` (`baseline_wd1.0_frac0.3_s0`) | 100 | 3200 | 121.41 | 26.82 | 0.1107 | 0.4737 | `[4, 44, 13, 10, 41]` |
| `wd = 0.0` (`grid_cuda_wd0.0_frac0.3_s0`) | 100 | `null` | 121.41 | 2326.37 | 0.1107 | 0.1109 | `[44, 1, 36, 3, 11]` |
