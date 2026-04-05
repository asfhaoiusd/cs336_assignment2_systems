# import torch
# from timeit import default_timer as timer

# def benchmarking(hyperparameters, data, num_warmup, num_trials):
#     for _ in range(num_warmup):
#         run()

#     if torch.cuda.is_available():
#         torch.cuda.synchronize()
    
#     times: list[float] = []
    
#     for trial in range(num_trials):
#         start_time = timer()
        
#         if torch.cuda.is_available():
#             torch.cuda.synchronize()

#         end_time = timer()
#         time = end_time - start_time
#         times.append(time * 1000)
    
#     mean = mean(times)
        
#     return times, mean

from __future__ import annotations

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

MODEL_CONFIGS: dict[str, dict[str, int]] = {
    "small":  {"d_model": 768,  "d_ff": 3072,  "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096,  "num_layers": 24, "num_heads": 16},
    "large":  {"d_model": 1280, "d_ff": 5120,  "num_layers": 36, "num_heads": 20},
    "xl":     {"d_model": 1600, "d_ff": 6400,  "num_layers": 48, "num_heads": 25},
    "2.7B":   {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
}

@dataclass(frozen=True)
class BenchmarkConfig:
    model_size: str = "small"
    vocab_size: int = 10_000
    context_length: int = 256
    batch_size: int = 1
    rope_theta: float = 10_000.0
    warmup_steps: int = 5
    timing_steps: int = 10
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    mode: str = "forward"  # "forward" | "train_step"


def load_tokens_from_assignment1_data_dir(
    data_dir: str | Path,
    split: str = "valid",
    max_bytes: int = 50_000_000,
) -> np.ndarray:
    """
    Loads token IDs from your assignment1 `data/` folder.

    Your folder currently contains raw `.txt` files (not pre-tokenized `.npy`/`.bin`).
    For benchmarking we just map raw bytes to token IDs in [0, 255] (byte-level),
    so we can drive the model with real dataset content without needing a tokenizer.
    """
    data_dir = Path(data_dir)
    if split not in {"train", "valid"}:
        raise ValueError("split must be 'train' or 'valid'")

    filename = "TinyStoriesV2-GPT4-train.txt" if split == "train" else "TinyStoriesV2-GPT4-valid.txt"
    path = data_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Expected dataset file not found: {path}")

    with path.open("rb") as f:
        raw = f.read(max_bytes)
    if len(raw) < 1024:
        raise ValueError(f"Dataset file seems too small after reading: {path} ({len(raw)} bytes)")

    # Map bytes -> token IDs. dtype must be numeric for cs336_basics.data.get_batch.
    return np.frombuffer(raw, dtype=np.uint8)

def create_model(cfg: BenchmarkConfig) -> BasicsTransformerLM:
    if cfg.model_size not in MODEL_CONFIGS:
        raise ValueError(f"Unknown size: {cfg.model_size}. Choose from {list(MODEL_CONFIGS.keys())}")
    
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


@torch.no_grad()
def _forward_only(model: torch.nn.Module, x: torch.Tensor) -> None:
    _ = model(x)


def _train_step(
    model: torch.nn.Module,
    optim: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    vocab_size: int,
) -> None:
    optim.zero_grad(set_to_none=True)
    out = model(x)
    loss = criterion(out.view(-1, vocab_size), y.view(-1))
    loss.backward()
    optim.step()


def run_benchmark(cfg: BenchmarkConfig, dataset_tokens: np.ndarray) -> dict[str, float | list[float]]:
    model = create_model(cfg).to(cfg.device)
    model.train()
    optim = AdamW(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    def step() -> None:
        x, y = get_batch(
            dataset=dataset_tokens,
            batch_size=cfg.batch_size,
            context_length=cfg.context_length,
            device=cfg.device,
        )
        if cfg.mode == "forward":
            _forward_only(model, x)
        elif cfg.mode == "train_step":
            _train_step(model, optim, criterion, x, y, cfg.vocab_size)
        else:
            raise ValueError("mode must be 'forward' or 'train_step'")

    # Warmup
    for _ in range(cfg.warmup_steps):
        step()
    if torch.cuda.is_available() and "cuda" in cfg.device:
        torch.cuda.synchronize()

    # Timed trials
    times_ms: list[float] = []
    for _ in range(cfg.timing_steps):
        if torch.cuda.is_available() and "cuda" in cfg.device:
            torch.cuda.synchronize()
        start = timer()
        step()
        if torch.cuda.is_available() and "cuda" in cfg.device:
            torch.cuda.synchronize()
        end = timer()
        times_ms.append((end - start) * 1000)

    return {
        "mean_ms": float(mean(times_ms)),
        "std_ms": float(stdev(times_ms)) if len(times_ms) > 1 else 0.0,
        "min_ms": float(min(times_ms)),
        "max_ms": float(max(times_ms)),
        "times_ms": times_ms,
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
            full_df = new_df
    else:
        full_df = new_df

    report_path.write_text(full_df.to_markdown(index=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BasicsTransformerLM with tokens from assignment1 data/ folder.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=r"F:\科研学习\python实践\cs336\assignment1-basics-main\data",
        help="Path to assignment1 data directory containing TinyStories *.txt files.",
    )
    parser.add_argument("--split", type=str, default="valid", choices=["train", "valid"])
    parser.add_argument("--max-bytes", type=int, default=50_000_000, help="Max bytes to read from the text file.")
    parser.add_argument("--model-size", type=str, default="small", choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--mode", type=str, default="forward", choices=["forward", "train_step"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--timing-steps", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--report-path",
        type=str,
        default="results/benchmark_results.md",
        help="Markdown report path for appending benchmark rows.",
    )
    parser.add_argument("--tag", type=str, default="", help="Optional run tag for grouping experiments.")
    args = parser.parse_args()

    cfg = BenchmarkConfig(
        model_size=args.model_size,
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        timing_steps=args.timing_steps,
        device=args.device,
        mode=args.mode,
    )

    tokens = load_tokens_from_assignment1_data_dir(args.data_dir, split=args.split, max_bytes=args.max_bytes)
    # Byte-level tokens are 0..255, but the model vocab may be larger; that's fine.
    results = run_benchmark(cfg, tokens)
    print(
        f"device={cfg.device} size={cfg.model_size} mode={cfg.mode} "
        f"bs={cfg.batch_size} ctx={cfg.context_length} mean={results['mean_ms']:.3f}ms std={results['std_ms']:.3f}ms"
    )
    print(f"{results['times_ms']}")

    report_row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tag": args.tag,
        "model_size": cfg.model_size,
        "mode": cfg.mode,
        "device": cfg.device,
        "batch_size": cfg.batch_size,
        "context_length": cfg.context_length,
        "vocab_size": cfg.vocab_size,
        "warmup_steps": cfg.warmup_steps,
        "timing_steps": cfg.timing_steps,
        "data_split": args.split,
        "max_bytes": args.max_bytes,
        "mean_ms": round(float(results["mean_ms"]), 6),
        "std_ms": round(float(results["std_ms"]), 6),
        "min_ms": round(float(results["min_ms"]), 6),
        "max_ms": round(float(results["max_ms"]), 6),
    }
    append_result_to_markdown(args.report_path, report_row)
    print(f"Saved markdown report row to: {args.report_path}")


if __name__ == "__main__":
    main()

# def benchmarking(run_func, hyperparameters, data, num_warmup, num_trials):
#     """
#     Args:
#         run_func: 实际要测的函数，接收 (hyperparameters, data)
#         ...
#     """
#     for _ in range(num_warmup):  
#         run_func(hyperparameters, data) 

#     if torch.cuda.is_available():
#         torch.cuda.synchronize()

#     times: list[float] = []
    
#     for trial in range(num_trials):
#         # 清理缓存（可选，避免显存碎片影响）
#         if torch.cuda.is_available(): 
#             torch.cuda.empty_cache()
        
#         # 同步，确保开始计时前 GPU 空闲
#         if torch.cuda.is_available():
#             torch.cuda.synchronize()
        
#         start_time = timer()
        
#         run_func(hyperparameters, data)
        
#         # 关键：同步 GPU，确保 kernel 执行完毕
#         if torch.cuda.is_available():
#             torch.cuda.synchronize()
        
#         end_time = timer()
        
#         elapsed_ms = (end_time - start_time) * 1000
#         times.append(elapsed_ms)
    

#     avg_time = mean(times)     
#     std_time = stdev(times) if len(times) > 1 else 0.0
    
#     return {
#         'times_ms': times,
#         'mean_ms': avg_time,
#         'std_ms': std_time,
#         'min_ms': min(times),
#         'max_ms': max(times)
#     }




