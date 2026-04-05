import torch
import timeit
import pandas as pd
# 显示进度
from tqdm import tqdm
from cs336_basics.model import scaled_dot_product_attention

# hyperparameters
batch_size = 4
num_heads = 1
d_models = [16, 32, 64, 128]
seq_lens = [256, 512, 1024, 2048]
loop = 100
warm_up = 5


# 现在是没有使用torch.compile的版本，想用的话把注释去掉，然后把文件名改成pytorch_atten_script.md
# @ torch.compile
def pytorch_atten_script(d_model, seq_len, device):
    try:
        f_times, b_times = [], []

        # Enable gradients so the backward benchmark has a computation graph.
        Q = torch.randn(batch_size, seq_len, d_model, device=device, dtype=torch.float32, requires_grad=True)
        K = torch.randn(batch_size, seq_len, d_model, device=device, dtype=torch.float32, requires_grad=True)
        V = torch.randn(batch_size, seq_len, d_model, device=device, dtype=torch.float32, requires_grad=True)
        
        # num-warmup
        for _ in tqdm(range(warm_up), desc = f"d = {d_model}, seq_len = {seq_len} Warmup"):
            with torch.no_grad():
                _ = scaled_dot_product_attention(Q, K, V)

        torch.cuda.reset_peak_memory_stats()

        # forward process
        for _ in tqdm(range(loop),desc = f"forward d = {d_model}, seq_len = {seq_len} Forward"):
            torch.cuda.synchronize()
            start_time = timeit.default_timer()
            with torch.no_grad():
                attn = scaled_dot_product_attention(Q, K, V)
            torch.cuda.synchronize()
            end_time = timeit.default_timer()
            f_times.append(end_time - start_time)
            # 为了保证这些梯度不会影响后面的backward过程，导致时间出现误差
            Q.grad = K.grad = V.grad = None
        del attn
        forward_peak_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

        for _ in tqdm(range(loop),desc = f"backward d = {d_model}, seq_len = {seq_len} Backward"):
            torch.cuda.synchronize()
            start_time = timeit.default_timer()
            attn = scaled_dot_product_attention(Q, K, V)
            loss = attn.sum()
            loss.backward()
            torch.cuda.synchronize()
            end_time = timeit.default_timer()
            b_times.append(end_time - start_time)
            Q.grad , K.grad , V.grad = None, None, None
        del Q, K, V
        torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"Out of memory error: d = {d_model}, seq_len = {seq_len}")
    
    forward_mean_s = sum(f_times) / len(f_times) if f_times else None
    forward_std_s = (
        (sum((t - forward_mean_s) ** 2 for t in f_times) / len(f_times)) ** 0.5
        if f_times
        else None
    )
    backward_mean_s = sum(b_times) / len(b_times) if b_times else None
    backward_std_s = (
        (sum((t - backward_mean_s) ** 2 for t in b_times) / len(b_times)) ** 0.5
        if b_times
        else None
    )

    result = {
        "seq_len": seq_len,
        "d_model": d_model,
        "forward_ms_mean": None if forward_mean_s is None else round(forward_mean_s * 1e3, 3),
        "forward_ms_std":  None if forward_std_s is None else round(forward_std_s * 1e3, 3),
        "backward_ms_mean": None if backward_mean_s is None else round(backward_mean_s * 1e3, 3),
        "backward_ms_std":  None if backward_std_s is None else round(backward_std_s * 1e3, 3),
        "fwd_peak_mem_MB":  None if forward_peak_mb is None else round(forward_peak_mb, 1),
        "batch_size": batch_size,
    }
    return result
    
def main():
    res = []
    devices = "cuda" if torch.cuda.is_available() else "cpu"
    assert devices == "cuda", "CUDA is not available"
    for d_model in d_models:
        for seq_len in seq_lens:
            result = pytorch_atten_script(d_model, seq_len, devices)
            res.append(result)
    
    res = pd.DataFrame(res)
    with open("pytorch_atten_script_without_compile.md", "w") as f:
        f.write(res.to_markdown())    

if __name__ == "__main__":
    main()
