# 模算术任务中的 Grokking：权重衰减、训练数据比例与泛化动力学（`grokking-study`）

本项目在素数模算术任务（$p = 97$）上复现 Power et al. (2022) 报道的 **Grokking（延迟泛化）** 现象，从**泛化速度（$\Delta$）× 泛化程度（终态准确率）× 泛化稳定性（达标后回落）**三个维度刻画 `weight_decay × train_frac` 90 次网格实验动力学，并结合参数范数、输入嵌入傅里叶频谱与 Logits 层 Restricted/Excluded Loss 界定 Omnigrok（Liu et al., 2022）、傅里叶电路（Nanda et al., 2023）与 Lazy→Rich（Kumar et al., 2023）三种理论的证据边界。

## 一键数据核验（Quick Verification）

任何审阅者均可在数秒内使用纯 Python 标准库（无需安装 PyTorch 或 Pandas）独立核验本仓库全部 90 组原始 `metrics.jsonl`、`summary.csv`、`meta.json` 及 E1/E5/E6 统计数字：

```bash
python3 -m scripts.audit_all_runs
```

## 核心发现概览（Key Findings）

| 维度 / 实验 | 核心指标与实测结果（全部经 `audit_all_runs.py` 核验） | 证据边界与后续检验 |
| --- | --- | --- |
| **泛化速度（E1 & E2–E4）** | 基线（`wd=1.0, frac=0.3`）3/3 泛化，中位 $\Delta = 3200$；90 组网格中 `67/90` 首次达到 `test_acc ≥ 0.99`（`q=0.95` 为 `68/90`，`q=0.90` 为 `70/90`），中位 $\Delta$ 跨度 `200`–`45,700`（含 1 组 `Δ=0`：`wd=3.0, frac=0.4, s0`） | 低数据区 `frac=0.2` 仅 3 种子存在均值/中位数反转（配对差值 `Δ_{wd=3}-Δ_{wd=1}` 为 `-5700, +5400, -3400`），待 **S6b**（10 种子配对检验）裁决；原基线为 MPS、网格为 CUDA，待 **S4** 消除硬件混杂 |
| **泛化程度（S2）** | 二元 `grokked` 阈值掩盖了无衰减区的显著部分泛化：如 `wd=0.0, frac=0.6` 三种子终态分别达 `71.97% / 92.75% / 72.26%`（均值 `78.99%`），`wd=0.0, frac=0.7` 另有 2 种子峰值达 `98.44%` 与 `92.67%` | 见 `results/supplementary/s2_grid_3d_metrics.csv` 与 `s2_final_acc_heatmap` |
| **泛化稳定性（S2 & S3）** | `67` 次达标运行中有 **`6/67`** 在 `step=100,000` 终态回落至 `< 0.99`（最极端 `wd=1.0, frac=0.7, s2` 终态测试 `30.78%` / 训练 `32.49%`）；全网格持续稳定达标（达标后最低 `≥0.95` 且终态 `≥0.99`）仅 **`1/90`** | 全批量恒定 `lr=1e-3` 叠加权重衰减引发后期优化失稳，待 **S5**（Cosine LR / 低 LR / 梯度裁剪反事实干预）检验 |
| **机制与理论边界（E5 & S6a）** | `wd=1.0` 轨迹中全局范数 `121.41→26.82` 先于泛化收缩，相对稀疏度 `S_5` 由 `0.1107→0.4737`，但 **Top-5 绝对范数和实际由 `593.77` 降至 `21.30`**（集中源自非目标频率衰减更快）；E5 `wd=0` 重评估与原始日志相差 `+1/6586`（`0.006681` vs `0.006529`）系 CPU/CUDA `float32` 边界精度差异 | 单轨迹相关性仅构成兼容性/结构性证据，待 **S6a**（Logits 2D DFT Restricted/Excluded Loss）检验电路形成与清理分离 |
| **模除法延伸（E6）** | `(a ÷ b) mod 97`（剔除 `b=0` 共 `9,312` 样本）3/3 泛化，中位 $\Delta = 5100$（模加法基线 `3200` 的 `1.59` 倍） | 模除法对应 $\mathbb{Z}_{97}^\times$ 乘法群离散对数结构，常规加法 DFT 不足以刻画其内部电路 |

## 仓库导航

```text
grokking-study/
├── README.md                          # 项目总览、三维发现与一键核验入口
├── REPRODUCE.md                       # 原始 E1-E6 + 新增审计与 S1-S6 复现命令
├── NOTES.md                           # 文献笔记、原始曲线观察与本人独立审计账本
├── AI_LOG.md                          # 全周期 AI 协助边界、审计记录与本人接管日志
├── PLAN.md                            # 初始实验计划书（Phase 0-5）
├── ENV.md                             # 软硬件环境与单步耗时基准
├── REPORT_DRAFT.md                    # [归档] 12/03 早期 AI 初稿（已弃用，仅作过程留痕）
├── configs/
│   ├── baseline.yaml & ext_*.yaml     # 原始 E1-E6 与延伸开关配置
│   └── supplementary/                 # [新增] S4/S5/S6b 补充实验独立配置
├── src/
│   ├── data.py                        # 模算术（+, -, ÷, poly）确定性数据划分
│   ├── model.py                       # 2 层因果 Decoder Transformer（422,755 参数，float32）
│   ├── train.py                       # 单次训练入口（支持 constant/cosine LR 与 grad_clip）
│   ├── sweep.py                       # 90 次网格调度、多进程与断点续跑
│   └── analysis/
│       ├── metrics.py                 # 延迟指标计算与汇总
│       ├── fourier.py                 # 输入 Embedding 傅里叶稀疏度
│       ├── e5_extract.py              # E5 检查点提取
│       └── circuit_loss.py            # [新增] S6a Logits 层 2D DFT Restricted/Excluded Loss
├── scripts/
│   ├── plot_e1_*.py ... plot_e6_*.py  # 保留原始 8 组 E1-E6 绘图脚本
│   ├── verify_all_numbers.py          # 原始数字核验脚本
│   ├── audit_all_runs.py              # [新增] S1 纯标准库全量 90 组日志独立核验
│   ├── analyze_stability_and_thresh.py# [新增] S2/S3 三维指标、阈值敏感性与 6 组回落诊断
│   ├── eval_restricted_excluded.py    # [新增] S6a 检查点 Restricted/Excluded Loss 评估与出图
│   ├── run_supplementary_exps.py      # [新增] S4/S5/S6b 实验调度与 S6b 配对 Wilcoxon 检验
│   └── plot_supp_figures.py           # [新增] 补充实验图表统一生成入口
├── tests/                             # 单元测试（原有 20 项 + 补充模块测试）
├── results/
│   ├── summary.csv                    # [不动] 原始 90 次网格汇总（保持原始数据真值）
│   ├── e5_mechanism_metrics.json      # [不动] 原始 E5 检查点指标
│   ├── runs/                          # 全部 103 个原始运行日志目录
│   └── supplementary/                 # [新增] S1 审计 JSON、S2/S3 三维指标与回落诊断表
└── figures/                           # 全部 PDF + PNG 图表（>=300 dpi）
```

## 快速开始

```bash
# 1. 无需额外依赖：一键独立核验全部 90 组日志与 S2/S3 数值表
python3 -m scripts.audit_all_runs
python3 -m scripts.analyze_stability_and_thresh --no-plot

# 2. 在完整 Python 环境（.venv 或 CUDA 环境）下运行测试与出图
.venv/bin/python -m pytest -v
.venv/bin/python -m scripts.plot_supp_figures

# 3. 预览 S4 / S5 / S6b 补充实验调度队列（20 runs）
python3 -m scripts.run_supplementary_exps --exp all --dry-run
```

详细复现命令、原始 E1–E6 与新增 S1–S6 汇总表见 [REPRODUCE.md](REPRODUCE.md)。注：体积较大的 `.pt` 模型检查点文件已通过 `.gitignore` 排除，可通过训练命令重新生成。
