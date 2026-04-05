# CS336 Spring 2025 Assignment 2: Systems

课程作业说明见：[cs336_spring2025_assignment2_systems.pdf](./cs336_spring2025_assignment2_systems.pdf)

English: For the official assignment specification, see the PDF above.

---

## 本项目说明（Repository overview）

本仓库是 **Stanford CS336（Spring 2025）Assignment 2: Systems** 的作业代码，主要围绕 **高性能注意力 / 分布式训练 / 系统级优化** 展开，在 `cs336_systems` 中实现了实验与可运行脚本，并通过 `tests/` 中的测试与课程提供的 `cs336-basics` 衔接。

### 核心内容

| 方向 | 说明 |
|------|------|
| **Flash Attention** | `flash_triton.py`：基于 Triton 的 FlashAttention 风格实现（前向 / 反向）；`flash_pytorch.py`：PyTorch 参考实现，便于对照与测试。 |
| **基准测试** | `benchmask_flash.py`：对不同实现做前向 / 反向耗时对比（可与 Triton `do_bench`、pandas 结果导出配合使用）；根目录可有 `flash_attention_benchmark.csv` 等结果文件。 |
| **分布式通信** | `naive_distribution.py`：`all_reduce` 简易基准（带宽估算等）；多进程需 `torchrun` 或 `world_size ≥ 2` 才有意义。 |
| **数据并行（DDP）** | `naive_ddp.py`：多进程 MNIST + 手写梯度 `all_reduce`；`naive_model.py`：配套小 MLP；`ddp_overlap_bucket.py`：分桶重叠通信与计算的 DDP 相关实验代码。 |
| **其它工具脚本** | `pytorch_atten_script.py`：PyTorch 注意力相关实验；`triton_sum.py`：Triton 入门 / 规约示例；`profiler.py`、`mixed_precision.py`、`benchmarking.py`：性能分析与混合精度等辅助代码。 |

### 测试

- `tests/test_attention.py`：注意力实现正确性与 Flash 相关测试（通过 `tests/adapters.py` 挂接 Triton / PyTorch 实现）。
- `tests/test_ddp.py`、`tests/test_ddp_individual_parameters.py`、`tests/test_sharded_optimizer.py`：分布式与优化器相关测试（依课程要求与本地环境而定）。

运行示例（在项目根目录）：

```sh
uv run pytest tests/ -k "flash" -q
```

或已自行创建虚拟环境时：

```sh
pytest tests/ -q
```

### 依赖与环境要点

- **Python**：`>=3.11,<3.13`（见 `pyproject.toml`）。
- **PyTorch**：约 `2.6.x`（非 Intel Mac 路径）；GPU 实验需要 **CUDA** 与可用的 **NCCL**（多卡 DDP）。
- **Triton**：与 PyTorch 版本匹配的 Triton（Flash / `benchmask_flash` 等需要）。
- **torchvision**：运行 `naive_ddp.py` 等 **MNIST** 脚本时需要；若未安装，可使用与 PyTorch 相同 CUDA 版本的索引安装，例如：
  `pip install torchvision --index-url https://download.pytorch.org/whl/cu124`
- **`cs336-basics`**：本地路径依赖，见下文 `pyproject.toml` 中的 `[tool.uv.sources]`；可替换为你自己的 Assignment 1 实现。

---

## Setup（课程原始说明，已更新目录描述）

This directory is organized as follows:

- [`./cs336-basics`](./cs336-basics): Module `cs336_basics` and its `pyproject.toml` (staff or your Assignment 1 LM code). Replace this directory if you use your own A1 implementation.
- [`./cs336_systems`](./cs336_systems): **Your systems assignment code** — FlashAttention-style kernels, distributed training experiments, benchmarks, and helpers (see table above).

Approximate layout:

```text
.
├── cs336-basics/          # cs336_basics (from assignment 1)
├── cs336_systems/         # assignment 2 implementations & scripts
│   ├── flash_triton.py
│   ├── flash_pytorch.py
│   ├── benchmask_flash.py
│   ├── naive_distribution.py
│   ├── naive_ddp.py
│   ├── naive_model.py
│   ├── ddp_overlap_bucket.py
│   └── ...
├── tests/
├── pyproject.toml
├── README.md
└── cs336_spring2025_assignment2_systems.pdf
```

If you use your own Assignment 1 code, replace `cs336-basics` or point `[tool.uv.sources]` in the outer `pyproject.toml` to your path.

### Install with `uv`

```sh
uv run python
```

You should be able to `import cs336_basics` and `import cs336_systems` after dependencies resolve. `uv run` installs packages according to `pyproject.toml`.

---

## Submitting（课程提交）

To submit for the course, run:

```sh
./test_and_make_submission.sh
```

This installs dependencies, runs tests, and builds a gzipped tarball. Graders can unzip and re-run the same script to verify.

---

## 许可与学术诚信

课程材料版权归课程方所有。若将本仓库公开到 GitHub，请遵守 **CS336 / 本校学术诚信政策**；他人可参考思路，但不应直接抄袭提交作业。

If you see issues with the assignment handout or starter code, you may open a GitHub issue or PR on the course repository (if applicable).
