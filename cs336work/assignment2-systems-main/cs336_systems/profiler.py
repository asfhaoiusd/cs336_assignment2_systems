from timeit import default_timer as timer
from statistics import mean, stdev
from dataclasses import dataclass
from pathlib import Path
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from cs336_basics.data import get_batch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
try:
    # Preferred when running as a module:
    #   uv run python -m cs336_systems.profiler
    from cs336_systems.benchmarking import load_tokens_from_assignment1_data_dir
except ModuleNotFoundError:
    # Fallback when running file directly:
    #   python cs336_systems/profiler.py
    from benchmarking import load_tokens_from_assignment1_data_dir

MODEL_CONFIGS: dict[str, dict[str, int]] = {
    "small":  {"d_model": 512,  "d_ff": 2048,  "num_layers": 8, "num_heads": 8},
    "medium": {"d_model": 1024, "d_ff": 4096,  "num_layers": 24, "num_heads": 16},
    "large":  {"d_model": 1280, "d_ff": 5120,  "num_layers": 36, "num_heads": 20},
    "xl":     {"d_model": 1600, "d_ff": 6400,  "num_layers": 48, "num_heads": 25},
    "2.7B":   {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
}

@dataclass(frozen=True)
class ProfilerConfig:
    model_size: str = "medium"
    vocab_size: int = 10_000
    context_length: int = 256
    batch_size: int = 1
    rope_theta: float = 10_000.0
    warmup_steps: int = 5
    timing_steps: int = 10
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    mode: str = "forward"  # "forward" | "train_step"

def create_model(cfg:ProfilerConfig)-> BasicsTransformerLM:
    if cfg.model_size not in MODEL_CONFIGS:
        raise ValueError(f" SB 你要的模型尺寸不存在{cfg.model_size}, 看看下面的选择，you are a fucking idiot {list(MODEL_CONFIGS.keys())}")
    config = MODEL_CONFIGS[cfg.model_size]

    return BasicsTransformerLM(
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        d_model=config["d_model"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
        rope_theta=cfg.rope_theta,
    )


# 无num_warmup版本
# def profiler(cfg:ProfilerConfig, x, y, tag: str = ''):
#     model = create_model(ProfilerConfig)
#     model.to(cfg.device)
#     model.train()
#     optim = AdamW(model.parameters(), lr=1e-3)
#     criterion = torch.nn.CrossEntropyLoss()

#     # forward
#     torch.cuda.synchronize()
#     ## 2. 开启详细的内存历史记录 
#     ##torch.cuda.memory._record_memory_history(max_entries=1_000_000, context='all', stacks='all')
#     torch.cuda.memory._recoed_memory_history( max_entries=1_000_000, context='all', stacks='all')
#     #重置峰值统计，准备测量接下来的核心代码的内存使用
#     torch.cuda.reset_peak_memory_stats()
#     out = model(x)
#     torch.cuda.synchronize()
#     forward_allocated_bytes = torch.cuda.memory_allocated()
#     forward_peak_memory = torch.cuda.max_memory_allocated()
#     #将结果保存为文件
#     torch.cuda.memory._dump_snapshot(f"memory_forward{('_' + tag) if tag else ''}.pickle")
#     # 关闭显存历史记录功能
#     torch.cuda.memory._record_memory_history(enabled=None)

#     # backward
#     loss = criterion(out.view(-1, cfg.vocab_size), y.view(-1))
#     torch.cuda.synchronize()
#     torch.cuda.memery._record_memory_history(max_entries=1_000_000, context='all', stacks='all')
#     torch.cuda.reset_peak_memory_stats()
#     loss.backward()
#     backward_allocated_bytes = torch.cuda.memory_allocated()
#     backward_peak_memory = torch.cuda.max_memory_allocated()
#     torch.cuda.memory._dump_snapshot(f"memory_backward{('_' + tag) if tag else ''}.pickle")
#     torch.cuda.memory._record_memory_history(enabled = None)
#     del out, loss

#     # optim_step
#     torch.cuda.synchronize()
#     torch.cuda.memery._record_memory_history(max_entries=1_000_000, context='all', stacks='all')
#     torch.cuda.reset_peak_memory_stats()
#     optim.step()
#     optim_step_allocated_bytes = torch.cuda.memory_allocated()
#     optim_step_peak_memory = torch.cuda.max_memory_allocated()
#     torch.cuda.memory._dump_snapshot(f"memory_optim_step{('_' + tag) if tag else ''}.pickle")
#     torch.cuda.memory._record_memory_history(enabled = None)
#     del optim
#     torch.cuda.empty_cache()

#     print(
#         f"[PEAK] forward  alloc={forward_allocated_bytes/1e9:.3f} GB, reserved={forward_peak_memory/1e9:.3f} GB\n"
#         f"[PEAK] backward alloc={backward_allocated_bytes/1e9:.3f} GB, reserved={backward_peak_memory/1e9:.3f} GB\n"
#         f"[PEAK] optim    alloc={optim_step_allocated_bytes/1e9:.3f} GB, reserved={optim_step_peak_memory/1e9:.3f} GB"
#     )
        
#     return

# 有num_warmup版本
def profiler(cfg: ProfilerConfig, x, y, tag: str = '') -> dict[str, float]:
    
    model = create_model(cfg) 
    model.to(cfg.device)
    model.train()
    optim = AdamW(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    print(f"Warming up for {cfg.warmup_steps} steps...")
    for _ in range(cfg.warmup_steps):
        out = model(x)
        loss = criterion(out.view(-1, cfg.vocab_size), y.view(-1))
        loss.backward()
        optim.step()
        optim.zero_grad()
        
    torch.cuda.synchronize()

    # --- Forward Pass ---
    torch.cuda.synchronize()
    torch.cuda.memory._record_memory_history(max_entries=1_000_000, context='all', stacks='all')
    torch.cuda.reset_peak_memory_stats()
    
    out = model(x)
    
    torch.cuda.synchronize()
    forward_allocated_bytes = torch.cuda.memory_allocated()
    forward_peak_memory = torch.cuda.max_memory_allocated()
    torch.cuda.memory._dump_snapshot(f"memory_forward{('_' + tag) if tag else ''}.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)

    # --- Backward Pass ---
    loss = criterion(out.view(-1, cfg.vocab_size), y.view(-1))
    torch.cuda.synchronize()
    torch.cuda.memory._record_memory_history(max_entries=1_000_000, context='all', stacks='all')
    torch.cuda.reset_peak_memory_stats()
    
    loss.backward()
    
    backward_allocated_bytes = torch.cuda.memory_allocated()
    backward_peak_memory = torch.cuda.max_memory_allocated()
    torch.cuda.memory._dump_snapshot(f"memory_backward{('_' + tag) if tag else ''}.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)
    del out, loss

    # --- Optimizer Step ---
    torch.cuda.synchronize()
    torch.cuda.memory._record_memory_history(max_entries=1_000_000, context='all', stacks='all')
    torch.cuda.reset_peak_memory_stats()
    
    optim.step()
    
    optim_step_allocated_bytes = torch.cuda.memory_allocated()
    optim_step_peak_memory = torch.cuda.max_memory_allocated()
    torch.cuda.memory._dump_snapshot(f"memory_optim_step{('_' + tag) if tag else ''}.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)
    
    del optim
    torch.cuda.empty_cache()

    print(
        f"[PEAK] forward  alloc={forward_allocated_bytes/1e9:.3f} GB, peak={forward_peak_memory/1e9:.3f} GB\n"
        f"[PEAK] backward alloc={backward_allocated_bytes/1e9:.3f} GB, peak={backward_peak_memory/1e9:.3f} GB\n"
        f"[PEAK] optim    alloc={optim_step_allocated_bytes/1e9:.3f} GB, peak={optim_step_peak_memory/1e9:.3f} GB"
    )
    return {
        "forward_alloc_gb": forward_allocated_bytes / 1e9,
        "forward_peak_gb": forward_peak_memory / 1e9,
        "backward_alloc_gb": backward_allocated_bytes / 1e9,
        "backward_peak_gb": backward_peak_memory / 1e9,
        "optim_alloc_gb": optim_step_allocated_bytes / 1e9,
        "optim_peak_gb": optim_step_peak_memory / 1e9,
    }


def append_result_to_markdown(report_path: str | Path, row: dict[str, object]) -> None:
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])

    if report_path.exists():
        try:
            old_df = pd.read_csv(report_path, sep="|", engine="python", skiprows=[1]).dropna(axis=1, how="all")
            old_df.columns = [c.strip() for c in old_df.columns]
            for col in old_df.select_dtypes(include=["object"]).columns:
                old_df[col] = old_df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
            full_df = pd.concat([old_df, new_df], ignore_index=True)
        except Exception:
            # If the existing file is not parseable, overwrite with the latest full table.
            full_df = new_df
    else:
        full_df = new_df

    report_path.write_text(full_df.to_markdown(index=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Profile BasicsTransformerLM memory usage on CUDA.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=r"F:\科研学习\python实践\cs336\assignment1-basics-main\data",
        help="Path to assignment1 data directory containing TinyStories *.txt files.",
    )
    parser.add_argument("--split", type=str, default="valid", choices=["train", "valid"])
    parser.add_argument("--max-bytes", type=int, default=50_000_000, help="Max bytes to read from dataset text file.")
    parser.add_argument("--model-size", type=str, default="small", choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tag", type=str, default="", help="Suffix for snapshot filenames.")
    parser.add_argument(
        "--report-path",
        type=str,
        default="results/profiler_results.md",
        help="Markdown report path for appending experiment rows.",
    )
    args = parser.parse_args()

    if "cuda" not in args.device:
        raise ValueError("profiler.py currently supports CUDA only. Use --device cuda.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available but profiler requires CUDA memory APIs.")

    cfg = ProfilerConfig(
        model_size=args.model_size,
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        device=args.device,
    )

    tokens = load_tokens_from_assignment1_data_dir(
        data_dir=args.data_dir,
        split=args.split,
        max_bytes=args.max_bytes,
    )
    x, y = get_batch(
        dataset=tokens,
        batch_size=cfg.batch_size,
        context_length=cfg.context_length,
        device=cfg.device,
    )
    metrics = profiler(cfg, x, y, tag=args.tag)
    report_row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tag": args.tag,
        "model_size": cfg.model_size,
        "device": cfg.device,
        "batch_size": cfg.batch_size,
        "context_length": cfg.context_length,
        "vocab_size": cfg.vocab_size,
        "warmup_steps": cfg.warmup_steps,
        "data_split": args.split,
        "max_bytes": args.max_bytes,
        **{k: round(v, 6) for k, v in metrics.items()},
    }
    append_result_to_markdown(args.report_path, report_row)
    print(f"Saved markdown report row to: {args.report_path}")

if __name__ == "__main__":
    main()