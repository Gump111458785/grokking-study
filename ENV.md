# 软硬件环境记录（ENV.md）

## 硬件环境

- **主机 / 芯片**：Apple M5（ARM64 / Apple Silicon）
- **CPU 核心数**：10 核
- **内存**：16 GB 统一内存
- **GPU / 加速后端**：Apple M5 集成 GPU（Metal / PyTorch `mps` 后端）；无 NVIDIA CUDA GPU

## 软件环境

- **操作系统**：macOS 26.6（Build 25G72）
- **虚拟环境**：`.venv`（通过 `uv` 基于系统 `/usr/bin/python3` 创建）
- **Python**：3.9.6
- **PyTorch**：2.8.0
  - `torch.cuda.is_available()`: `False`
  - `torch.backends.mps.is_built()`: `True`
  - `torch.backends.mps.is_available()`: `True`（在沙盒外运行时可用；受限沙盒内仅 CPU 可用）
- **主要依赖包**：
  - `numpy`: 2.0.2
  - `pandas`: 2.3.3
  - `matplotlib`: 3.9.4
  - `pyyaml`: 6.0.3
  - `pytest`: 8.4.2

## 冒烟测试实测耗时（2000 步，`frac = 0.3`，`n_train = 2823`，`float32`）

| 运行 ID | 设备 | 总耗时 (s) | 单步耗时 (ms/step) | 100k 步预估单次耗时 |
| --- | --- | --- | --- | --- |
| `smoke_cpu_s0` | `cpu` | 266.36 | 133.18 | ~3.70 小时 |
| `smoke_mps_s0_r2` | `mps` | 58.72 | 29.36 | ~49 分钟 |
| `smoke_cuda_s0` (`cad-v1`) | `cuda` (RTX 4090) | 17.28 | 8.64 | ~14 分钟（单跑） |

## 远程 GPU 服务器环境（`cad-v1`，用于 Phase 2 网格扫描）

- **主机**：`cad-v1`（Ubuntu Linux，`10.30.41.183:22085`）
- **GPU**：NVIDIA GeForce RTX 4090（24,564 MiB VRAM，Driver `560.31.02`，CUDA `12.6`）
- **Python 环境**：`/root/miniconda3/envs/qwen-sft/bin/python`（Python `3.11.18`）
- **PyTorch**：`2.9.1+cu128`（`torch.cuda.is_available() == True`）
