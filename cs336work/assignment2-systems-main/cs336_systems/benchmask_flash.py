import torch
import math
import triton.testing
import pandas as pd
import itertools
from flash_triton import FlashAttentionFunc

def benchmark_attention(num_warms,
                        impl_name, 
                        attention_fn, 
                        seq_len, 
                        d_model, 
                        dtype, 
                        batch_size=1, 
                        is_causal=True, 
                        device='cuda'):

    q = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype, requires_grad=True)

    grad_out = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype)

    for _ in range(num_warms):
        # 使用位置参数：torch.autograd.Function.apply 不接受关键字参数
        o = attention_fn(q, k, v, is_causal)
        if o.requires_grad:
            q.grad = None
            k.grad = None
            v.grad = None
    
    def forward_fn():
        return attention_fn(q, k, v, is_causal)

    forward_time = triton.testing.do_bench(forward_fn)

    def backward_fn():
        # 使用位置参数：torch.autograd.Function.apply 不接受关键字参数
        o = attention_fn(q, k, v, is_causal)
        o.backward(grad_out)
        q.grad = None
        k.grad = None
        v.grad = None
    
    backward_time = triton.testing.do_bench(backward_fn) - forward_time

    end_to_end_time = triton.testing.do_bench(backward_fn)

    return {
        "implementation": impl_name,
        "seq_len": seq_len,
        "d_model": d_model,
        "dtype": str(dtype),
        "batch_size": batch_size,
        "is_causal": is_causal,
        "forward_ms": forward_time,
        "backward_ms": backward_time,
        "end_to_end_ms": end_to_end_time,
    }

def pytorch_attention(q, k, v, is_causal = True):
    scale = 1.0 / math.sqrt(q.shape[-1])
    s = scale * torch.matmul(q , k.transpose(-2, -1))

    if is_causal:
        seq_len = q.shape[1]
        mask = torch.triu(torch.ones(seq_len, seq_len, dtype=q.dtype, device=q.device), diagonal=1).bool()
        s = torch.where(mask, s, torch.tensor(float('-inf'), dtype=q.dtype, device=q.device))

    attn = torch.softmax(s, dim=-1)

    return torch.matmul(attn, v)


def main():
    seq_lengths = [128, 512, 1024, 2048, 4096]
    d_models = [64, 128, 512, 1024, 2048, 4096]
    dtypes = [torch.bfloat16]

    results = []

    print("Starting benchmarking...")
    print(f"Testing {len(seq_lengths)} sequence lengths, {len(d_models)} embedding dims, {len(dtypes)} dtypes")
    print(f"Total configurations: {len(seq_lengths) * len(d_models) * len(dtypes) * 2}")  # *2 for flash and pytorch

    for seq_len, d_model, dtype in itertools.product(seq_lengths, d_models, dtypes):
        print(f"\nTesting seq_len={seq_len}, d_model={d_model}, dtype={dtype}")

        try:
            print("  - PyTorch attention...")
            pytorch_result = benchmark_attention(
                5, 'PyTorch', pytorch_attention, seq_len, d_model, dtype
            )
            results.append(pytorch_result)
            print(f"    Forward: {pytorch_result['forward_ms']:.3f}ms, Backward: {pytorch_result['backward_ms']:.3f}ms")
        except RuntimeError as e:
            print(f"  - PyTorch attention OOM: {e}")
            results.append({
                'implementation': 'PyTorch',
                'seq_len': seq_len,
                'd_model': d_model,
                'dtype': str(dtype),
                'forward_ms': 'OOM',
                'backward_ms': 'OOM',
                'end_to_end_ms': 'OOM'
            })

        try:
            print("  - FlashAttention-2...")
            flash_result = benchmark_attention(
                5, 'FlashAttention2', FlashAttentionFunc.apply, seq_len, d_model, dtype
            )
            results.append(flash_result)
            print(f"    Forward: {flash_result['forward_ms']:.3f}ms, Backward: {flash_result['backward_ms']:.3f}ms")
        except RuntimeError as e:
            print(f"  - FlashAttention-2 OOM: {e}")
            results.append({
                'implementation': 'FlashAttention2',
                'seq_len': seq_len,
                'd_model': d_model,
                'dtype': str(dtype),
                'forward_ms': 'OOM',
                'backward_ms': 'OOM',
                'end_to_end_ms': 'OOM'
            })

    df = pd.DataFrame(results)

    df.to_csv('flash_attention_benchmark.csv', index=False)
    print("\n" + "="*80)
    print("Benchmark complete! Results saved to flash_attention_benchmark.csv")
    print("="*80)

    print("\nSample results:")
    print(df.head(20).to_string())

    return df


if __name__ == "__main__":
    main()