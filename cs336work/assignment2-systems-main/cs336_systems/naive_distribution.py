import torch
import torch.distributed as dist
import time
import os
import argparse
from torch.multiprocessing.spawn import spawn

def setup(master_addr, master_port, rank, world_size, backend):
    "初始化分布式训练环境"
    """
    主节点地址是用于指定分布式训练的主节点地址。
    在分布式训练中，主节点负责协调各个工作节点（rank）之间的通信和计算任务分配。
    主节点地址通常是一个网络地址，例如 IP 地址或域名。
    在单机训练时，主节点地址通常设置为 "localhost"。
    在多机训练时，主节点地址通常设置为多台机器的 IP 地址或域名。
    """
    #设计主节点地址
    os.environ['MASTER_ADDR'] = master_addr
    #设计主节点端口
    os.environ['MASTER_PORT'] = str(master_port)
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    print(f"Rank {rank} initialized with {world_size} processes")

def cleanup():
    "清理分布式训练环境"
    dist.destroy_process_group()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def benchmark_all_reduce(rank, world_size, tensor_size_mb, backend, device, master_addr, master_port):
    setup(master_addr, master_port, rank, world_size, backend)
    if device == "cuda":
        torch.cuda.set_device(rank)
        torch.cuda.empty_cache()

    tensor_size_bytes = tensor_size_mb * 1024 * 1024
    num_elements = tensor_size_bytes // 4
    tensor_data = torch.randn(num_elements, device = device)

    for _ in range(5):
        dist.all_reduce(tensor_data, op=dist.ReduceOp.SUM)
        if device == "cuda":
            torch.cuda.synchronize()

    dist.barrier()

    start_time = time.time()
    num_iterations = 10

    for _ in range(num_iterations):
        dist.all_reduce(tensor_data, op = dist.ReduceOp.SUM)

    if device == "cuda":
        torch.cuda.synchronize()

    end_time = time.time()
    duration = end_time - start_time
    avg_time = duration / num_iterations
    
    # 粗算等效带宽（GiB/s）：all_reduce 常按「约 2×tensor 量」参与通信估算
    #这个计算出来的结果会很魔幻，因为只有单卡，所以很多数据量都看不到了，所以这个结果会很逆天
    bandwidth_gbps = (2 * tensor_size_bytes / avg_time) / (1024**3)

    if rank == 0:
        print(f"Backend: {backend}, Device: {device}, World Size: {world_size}, Tensor Size: {tensor_size_mb}MB")
        print(f"Average time per all-reduce: {avg_time * 1000:.4f} ms")
        print(f"Achieved Bandwidth (approx): {bandwidth_gbps:.4f} GiB/s\n")

    local_result = {
            'rank': rank,
            'world_size': world_size,
            'backend': backend,
            'device': device,
            'tensor_size_mb': tensor_size_mb,
            'avg_time_ms': avg_time * 1000.0,
            'bandwidth_gbps': bandwidth_gbps
        }
    gathered_results = [None for _ in range(world_size)]
    dist.all_gather_object(gathered_results, local_result)

    cleanup()
    if rank == 0:
        print("All-reduce Benchmark Results:")
        for result in gathered_results:
            print(f"Rank {result['rank']}:")
            print(f"  World Size: {result['world_size']}")
            print(f"  Backend: {result['backend']}")
            print(f"  Device: {result['device']}")
            print(f"  Tensor Size: {result['tensor_size_mb']}MB")
            print(f"  Average Time: {result['avg_time_ms']:.4f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--master_addr', type=str, default='localhost')
    parser.add_argument('--master_port', type=int, default=29500)
    parser.add_argument('--backend', type=str, default='nccl')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--tensor_size_mb', type=int, default=1024)
    parser.add_argument('--num_iterations', type=int, default=10)
    # 单进程调试：rank=0, world_size=1。多卡请用 torchrun 并传不同 rank/world_size。
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    args = parser.parse_args()

    benchmark_all_reduce(
        args.rank,
        args.world_size,
        args.tensor_size_mb,
        args.backend,
        args.device,
        args.master_addr,
        args.master_port,
    )


