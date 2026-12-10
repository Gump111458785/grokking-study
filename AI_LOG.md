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

## 2026-12-03 · Phase 2：相图网格（E2–E4）

- **做了什么**：
  1. 先在本机 MacBook M5 上实测并发配置（`2×MPS` 有效约 `28.44 ms/step`）并启动 Phase 2 网格扫描；根据你随后“停掉本机、迁移到 `cad-v1` 服务器并放入 `tmux`”的指示，终止本机任务（保留已跑至 95,700 步的两组中断目录未删）。
  2. 为 [src/sweep.py](src/sweep.py) 增加 `spawn` 进程上下文、`--run-prefix` 与 `--log-ckpt-runs` 支持，避免跨设备重跑覆盖已有目录；同步代码与 Phase 1 基线到 `cad-v1`（`10.30.41.183`，RTX 4090，`qwen-sft` 环境），完成 2000 步 CUDA 冒烟基准（`8.64 ms/step`）。
  3. 在 `cad-v1` 的 `tmux` 会话 `grokking` 中以 `--device cuda --workers 4 --run-prefix grid_cuda2_` 跑完剩余 83 组（与先完成的 4 组 `grid_cuda_*` 及 Phase 1 的 3 组基线共同构成完整 90 组网格），并为 `grid_cuda_wd0.0_frac0.3_s0` 保存 40 个对数间隔检查点供 Phase 3 使用。
  4. 将全部运行日志与 [results/summary.csv](results/summary.csv)（90 行数据 + 表头共 91 行）回传本地并逐一核验（每组均 1001 行、0 NaN、与重新计算的 `t_train`/`t_test`/`Δ` 完全一致）。
  5. 编写并执行 4 个独立绘图脚本（[scripts/plot_e2_wd_slice.py](scripts/plot_e2_wd_slice.py)、[scripts/plot_e3_frac_slice.py](scripts/plot_e3_frac_slice.py)、[scripts/plot_e4_delta_heatmap.py](scripts/plot_e4_delta_heatmap.py)、[scripts/plot_e4_grok_count_heatmap.py](scripts/plot_e4_grok_count_heatmap.py)），输出 PDF 与 PNG 至 [figures/](figures/)。
- **遇到的问题及解决方式**：
  1. **SSH 别名 `cad-v1-proxy` 未定义**：`~/.ssh/config` 中无 `cad-v1-proxy` 且默认解析到 `198.18.1.241` 失败，改用配置文件中 `id_ed25519_cad_v1` 对应的 `10.30.41.183:22085` 成功连接 `cad-v1`（RTX 4090）。
  2. **任务迁移至 `tmux` 不覆盖原则**：从 `nohup` 迁移到 `tmux` 会话 `grokking` 时，使用新的 `--run-prefix grid_cuda2_` 保留了此前已完成与中断的 `grid_cuda_*` 目录，`sweep.py` 自动跳过已完成项。
  3. **简体汉字缺字警告**：`PingFang HK` 缺失“迟”字（U+8FDF），将 [scripts/common_plot.py](scripts/common_plot.py) 首选字体改为 `STHeiti`（后备 `Arial Unicode MS`）并重绘 E1–E4 全部图表，消除所有缺字警告。
- **你是否修改或否决了 Agent 的方案 / 需要决定的事项**：
  - 由你决定中途将 Phase 2 从本机 M5 迁移至 `cad-v1` RTX 4090 服务器并放入 `tmux` 运行。
  - 待检查点 2 确认：请查看相图与切片结果并记录第一版观察，确认后进入 Phase 3（机制分析 E5）。

## 2026-12-03 · Phase 3：机制分析（E5）

- **做了什么**：
  1. 根据你“代写第一版观察并直接运行下一阶段”的指示，在 [NOTES.md](NOTES.md) 补充了 Phase 2 相图与 Phase 3 机制分析的纯客观现象初稿。
  2. 编写 [src/analysis/e5_extract.py](src/analysis/e5_extract.py)，对 `baseline_wd1.0_frac0.3_s0`（会 grok）与 `grid_cuda_wd0.0_frac0.3_s0`（未 grok）各自保存的 39 个按对数间隔采样的模型检查点（`step 0`–`100,000`）进行全量评估，计算傅里叶稀疏度、Top-5 频率及 `k = 1..48` 频谱，输出 [results/e5_mechanism_metrics.json](results/e5_mechanism_metrics.json)。
  3. 编写并执行两个独立绘图脚本 [scripts/plot_e5_mechanism_curves.py](scripts/plot_e5_mechanism_curves.py) 和 [scripts/plot_e5_embedding_spectrum.py](scripts/plot_e5_embedding_spectrum.py)，生成并核查了 [figures/e5_mechanism_curves.pdf](figures/e5_mechanism_curves.pdf)/`.png` 与 [figures/e5_embedding_spectrum.pdf](figures/e5_embedding_spectrum.pdf)/`.png`。
- **遇到的问题及解决方式**：
  - 无报错；两套对数间隔检查点已分别在 Phase 1 与 Phase 2 同步保存，直接在本机完成提取与绘图。
- **你是否修改或否决了 Agent 的方案 / 需要决定的事项**：
  - 待检查点 3 确认：请审核 E5 图表与 [NOTES.md](NOTES.md) 中的客观现象记录并自行补充理论对比结论；同时确认进入 Phase 4（延伸实验 E6），或直接指定 Phase 4 的延伸实验选择与参数配置。

## 2026-12-03 · Phase 4：延伸实验（E6）

- **做了什么**：
  1. 根据你“代为判断 Phase 3 理论解释、并按推荐直接执行 Phase 4 延伸实验”的指示，在 [NOTES.md](NOTES.md) 补充了 Omnigrok、Nanda 傅里叶电路与 Kumar lazy→rich 三种理论的对照草稿。
  2. 补齐 Phase 4 三个延伸开关的配置模板（[configs/ext_dropout.yaml](configs/ext_dropout.yaml)、[configs/ext_adam.yaml](configs/ext_adam.yaml)、[configs/ext_sgd.yaml](configs/ext_sgd.yaml)、[configs/ext_op_div.yaml](configs/ext_op_div.yaml)、[configs/ext_op_sub.yaml](configs/ext_op_sub.yaml)、[configs/ext_op_poly.yaml](configs/ext_op_poly.yaml)）及开关单元测试 [tests/test_phase4_switches.py](tests/test_phase4_switches.py)，全部 20 项单元测试通过。
  3. 选定“换更难的运算：模除法 $c = (a \div b) \bmod 97$（剔除 $b=0$ 共 9,312 样本，沿用基线 `wd=1.0, frac=0.3`）”在 `cad-v1` RTX 4090 上并行跑完 `seed = 0, 1, 2`（各 100,000 步）并回传日志核验（均 1001 行、0 NaN）。
  4. 编写并执行 [scripts/plot_e6_extension.py](scripts/plot_e6_extension.py)，生成并检查了 [figures/e6_div_comparison.pdf](figures/e6_div_comparison.pdf)/`.png`。
- **遇到的问题及解决方式**：
  - 无报错；在 `cad-v1` 空闲状态下 3 种子并行约 17.5 分钟全部完成。
- **你是否修改或否决了 Agent 的方案 / 需要决定的事项**：
  - 由你授权 Agent 推荐并执行延伸实验配置（模除法 `a ÷ b mod 97`）及撰写 Phase 3 理论对照初稿。
  - 待检查点 4 确认：请确认延伸实验 E6 结果是否通过，确认后将进入最后的 Phase 5（整理交付：`REPRODUCE.md`、汇总表、最终图表检查与 `AI_LOG.md` 补全）。

## 2026-12-03 · Phase 5：整理交付

- **做了什么**：
  1. 编写独立数据核验脚本 [scripts/verify_all_numbers.py](scripts/verify_all_numbers.py)，从原始 `metrics.jsonl` 重新计算并核对 `results/summary.csv`（90 行）、E5 检查点（39 + 39 个）以及 E6 模除法 3 个种子的全部关键数字（零偏差）。
  2. 从 `results/` 重新运行全部 8 个独立绘图脚本，定稿输出全部 8 组共 16 个图表文件（PDF + PNG，中文字体与数学负号均正常显示，风格统一）。
  3. 编写 [REPRODUCE.md](REPRODUCE.md)，列出全部 8 张图的一条命令复现方法、实验与测试运行命令以及 E1–E6 完整结果汇总表。
  4. 补全本工作日志并完成 `Phase 5` git 提交。
- **遇到的问题及解决方式**：
  - **独立核对发现并纠正汇报加总笔误**：检查点 2 汇报正文中将 `18 + 18 + 15 + 15 + 1` 心算写为 `64/90`（`26` 次未 grok）；经 Phase 5 独立脚本 [scripts/verify_all_numbers.py](scripts/verify_all_numbers.py) 统计 `summary.csv` 核实，准确值为 **`67 / 90`** 次发生 grokking、**`23 / 90`** 次未发生（各格子分布表 `3/3`、`1/3`、`0/3` 数值本身均准确无误）。已在本日志和最终汇报中如实修正记录。
- **你是否修改或否决了 Agent 的方案 / 需要决定的事项**：
  - 所有工程阶段（Phase 0–Phase 5）已完成，请按 [PLAN.md](PLAN.md) 继续完成文献精读核对、微调 [NOTES.md](NOTES.md) 并撰写课程报告正文与最终结论。

## 2026-12-03 · 补充整理与归档（文献核对、NOTES 定稿草稿与报告初稿）

- **做了什么**：
  1. 联网检索核对了四篇核心文献（Power et al., 2022; Nanda et al., 2023; Liu et al., 2022; Kumar et al., 2023）的核心机制与 Power et al. (2022) Appendix A.1 超参数细节，补全 [NOTES.md](NOTES.md) 中的超参数核对表、四篇文献“解释了什么/没解释什么”梳理以及 Phase 2–3 理论判断定稿草稿。
  2. 结合全部实测日志、8 组图表与本工作日志，撰写了完整的课程报告与附录（含“个人贡献总结”与“AI 使用反思”）初稿 [REPORT_DRAFT.md](REPORT_DRAFT.md)，供你后续核对定稿。
  3. 清理归档远程 `cad-v1` 上已空闲的 `grokking` tmux 会话（保留实验目录作备份），并在本地完成最终测试、数字核验与 git 提交归档。
- **遇到的问题及解决方式**：
  - 无；全部数字均与 `scripts/verify_all_numbers.py` 核验结果一致。
- **你是否修改或否决了 Agent 的方案 / 需要决定的事项**：
  - 应你要求由 Agent 代为完成文献笔记、理论判断定稿草稿以及课程报告与 AI 反思初稿；请你在提交课程报告前亲自对照原文 PDF 与 [REPORT_DRAFT.md](REPORT_DRAFT.md) 核验、调整并定稿。

## 2026-12-09 · Phase 6：第三方审计、仓库架构升级与 S1–S6 工程脚手架

- **做了什么**：
  1. **第三方审查与问题识别**：引入外部审查对仓库数据、统计口径与理论论述做全面审计，发现四项关键问题：(a) 单一 `99%` 首次达标阈值掩盖了无衰减区的部分泛化（如 `wd=0, frac=0.6` 均值 `78.99%`）及 `6/67` 次达标后终态回落；(b) `frac=0.2` 仅 3 种子存在均值/中位数反转；(c) E5 中相对稀疏度 `S_5` 上升（`0.1107→0.4737`）与 Top-5 绝对范数下降（`593.77→21.30`）并行；(d) E1 基线（MPS）与网格（CUDA）存在硬件混杂，且 E5 `wd=0` CPU 重评估与 CUDA 原始日志相差 `+1/6586`（`0.006681` vs `0.006529`）。
  2. **S1–S3 独立审计与三维诊断脚本**：新增纯标准库核验脚本 [scripts/audit_all_runs.py](scripts/audit_all_runs.py) 与三维分析脚本 [scripts/analyze_stability_and_thresh.py](scripts/analyze_stability_and_thresh.py)，在不修改原始 `results/summary.csv` 的前提下生成 `results/supplementary/audit_report.json`、`s2_grid_3d_metrics.csv`、`s2_stability_and_thresholds.json` 与 `s3_collapse_diagnostics.json`。
  3. **S4 / S5 / S6a / S6b 补实验基础设施**：向后兼容地为 [src/train.py](src/train.py) 增加 `cosine` 学习率调度与 `grad_clip_norm` 开关；新增 [src/analysis/circuit_loss.py](src/analysis/circuit_loss.py)（Logits 层 2D DFT Restricted/Excluded Loss）、[scripts/eval_restricted_excluded.py](scripts/eval_restricted_excluded.py)、[scripts/run_supplementary_exps.py](scripts/run_supplementary_exps.py)（含 S6b 配对 Bootstrap 与精确双侧 Wilcoxon 检验）、[scripts/plot_supp_figures.py](scripts/plot_supp_figures.py)、`configs/supplementary/` 配置集与 [tests/test_supplementary.py](tests/test_supplementary.py)。
  4. **仓库文档与历史隔离**：在 [REPORT_DRAFT.md](REPORT_DRAFT.md) 顶部添加历史归档横幅；升级 [README.md](README.md) 与 [REPRODUCE.md](REPRODUCE.md)，并在 [NOTES.md](NOTES.md) 末尾预留第 4 节供研究者本人手写一手文献精读与实验观察账本。
- **可委托边界声明（明确保留给研究者本人的环节）**：
  - AI 仅承担本阶段的数据审计脚手架、补充实验代码与仓库结构整理；**四篇原论文精读、CUDA 上执行 S4/S5/S6b 并解读结果、填写 [NOTES.md](NOTES.md) 第 4 节一手观察、以及从空白起草最终提交稿 `REPORT.md`** 均保留由研究者本人独立主导完成。

## 2026-12-09 – 2026-12-29 · Phase 7：本人主导精读、补实验与独立撰稿（待本人持续追加）

- `[ ]` 精读 Power [1]、Liu [2]、Nanda [3]、Kumar [4] 原文并在 `NOTES.md` 第 4 节记录读书笔记
- `[ ]` 在 `.venv` 中渲染 S2/S3 补充图表并亲自核查 6 组回落曲线
- `[ ]` 在 `cad-v1` 上运行 S4（3 runs）、S5（3 runs）、S6b（14 runs）及 S6a（Restricted/Excluded Loss）
- `[ ]` 从空白独立撰写 `REPORT.md`（正文 5,500–5,900 字）并记录对应 Git Commit Hash 与最终 tag `v3.0-submission`

## 2026-12-10 · 补充绘图（`supp_` 系列 4 张图）

- **日期**：2026-12-10
- **新增绘图脚本**：
  - [scripts/plot_supp_final_acc_heatmap.py](scripts/plot_supp_final_acc_heatmap.py)
  - [scripts/plot_supp_spike_zoom.py](scripts/plot_supp_spike_zoom.py)
  - [scripts/plot_supp_speed_vs_dips.py](scripts/plot_supp_speed_vs_dips.py)
  - [scripts/plot_supp_e5_absolute_spectrum.py](scripts/plot_supp_e5_absolute_spectrum.py)
- **生成图文件清单**：
  - `figures/supp_final_acc_heatmap.{pdf,png}`
  - `figures/supp_spike_zoom.{pdf,png}`
  - `figures/supp_speed_vs_dips.{pdf,png}`
  - `figures/supp_e5_absolute_spectrum.{pdf,png}`
- **说明**：未修改任何已有数据文件或已有图表；因当前仓库 `results/runs/` 下未保留 `.pt` 检查点文件，固定频率 `[4, 44, 13, 10, 41]` 额外曲线已跳过。
