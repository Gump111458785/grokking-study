# Grokking 现象复现与相图探究（`grokking-study`）

本项目系统复现 Power et al. (2022) 报道的 **Grokking（延迟泛化）** 现象，构建了 **权重衰减（`weight_decay`）× 训练数据比例（`train_frac`）** 90 次实验二维相图，结合检查点级离散傅里叶稀疏度与参数 L2 范数轨迹对比检验了 Omnigrok（Liu et al., 2022）、傅里叶电路（Nanda et al., 2023）与 Lazy→Rich（Kumar et al., 2023）三种理论解释，并拓展至模除法运算对比。

## 目录结构

```text
grokking-study/
├── PLAN.md                 # 任务计划书与研究设计
├── NOTES.md                # 文献笔记、Power et al. 附录核对与机制对比记录
├── AI_LOG.md               # 分阶段工程日志与纠错记录
├── ENV.md                  # 软硬件环境与基准耗时
├── REPRODUCE.md            # 单条命令复现全部图表与汇总结果表
├── REPORT_DRAFT.md         # 课程报告正文与附录（AI 使用反思）初稿
├── configs/                # 基线、冒烟测试及 Phase 4 延伸实验开关配置
├── src/
│   ├── data.py             # 模算术（+, -, ÷, a²+ab+b²）生成与种子确定性划分
│   ├── model.py            # 2 层因果 Decoder Transformer（422,755 参数，float32）
│   ├── train.py            # 单次全批量训练入口、JSONL 日志与检查点保存
│   ├── sweep.py            # 90 次网格调度、多进程并行与断点续跑
│   └── analysis/           # 延迟指标统计、傅里叶稀疏度分析与 E5 检查点提取
├── tests/                  # 数据划分、模型结构、傅里叶度量与延伸开关单元测试（20 项）
├── scripts/                # 独立绘图脚本（每图一脚本）及数字核验脚本
├── results/
│   ├── runs/<run_id>/      # 全部实验原始 config.yaml、meta.json 与 metrics.jsonl
│   ├── e5_mechanism_metrics.json
│   └── summary.csv         # Phase 2 90 次网格实验汇总表
└── figures/                # 全部 8 组图表（PDF + PNG）
```

## 快速开始

### 1. 环境与测试

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch pyyaml numpy pandas matplotlib pytest

# 运行全部 20 项单元测试
python -m pytest -v

# 从原始日志独立核对全部实验统计数字
python -m scripts.verify_all_numbers
```

### 2. 复现全部图表

全部 8 组图表均直接读取 `results/` 下的原始日志生成（同时输出 PDF 与 PNG 至 `figures/`），详见 [REPRODUCE.md](REPRODUCE.md)：

```bash
python -m scripts.plot_e1_baseline
python -m scripts.plot_e2_wd_slice
python -m scripts.plot_e3_frac_slice
python -m scripts.plot_e4_delta_heatmap
python -m scripts.plot_e4_grok_count_heatmap
python -m scripts.plot_e5_mechanism_curves
python -m scripts.plot_e5_embedding_spectrum
python -m scripts.plot_e6_extension
```

## 主要实验结果概览

| 实验 | 核心配置 | 结果摘要 | 对应图表 |
| --- | --- | --- | --- |
| **E1 基线复现** | `a + b mod 97`, `wd=1.0`, `frac=0.3`, 3 种子 | 3/3 grokking，`t_train=100`，`Δ = 3100 / 3600 / 3200` | `figures/e1_baseline_curves.{pdf,png}` |
| **E2–E4 相图网格** | `wd ∈ {0,0.1,0.3,1,3} × frac ∈ {0.2..0.7} × 3`（90 次） | **67/90** grokking，**23/90** 未发生；`Δ` 中位数 `200`–`45,700` | `figures/e2_*`, `e3_*`, `e4_*` |
| **E5 机制对照** | `wd=1.0` vs `wd=0.0`（各 39 个对数检查点） | `wd=1.0`：范数 `121.4→26.8`，稀疏度 `0.111→0.474`；`wd=0.0`：范数 `121.4→2326.4`，稀疏度 `0.111→0.111` | `figures/e5_mechanism_curves.*`, `e5_embedding_spectrum.*` |
| **E6 延伸实验** | `a ÷ b mod 97`, `wd=1.0`, `frac=0.3`, 3 种子 | 3/3 grokking，`Δ = 5100 / 5900 / 4500`（中位 `5100`） | `figures/e6_div_comparison.{pdf,png}` |

## 许可证与说明

本仓库用于《高级人工智能原理》课程研究与可复现归档；注：由于 `.pt` 模型权重文件体积较大，已通过 `.gitignore` 排除，可通过 [REPRODUCE.md](REPRODUCE.md) 中的训练命令重新生成。
