import torch
import torch.nn.functional as F
import random
import numpy as np
import os
import torch.distributed as dist
from torch.multiprocessing.spawn import spawn
from torchvision import datasets, transforms

try:
    from .naive_model import NaiveModel
except ImportError:
    from naive_model import NaiveModel

def setup(rank, world_size, backend):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(backend, rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def train(rank, world_size, backend):
    "随机种子"
    seed = 42
    torch.manual_seed(seed)
    #单gpu
    torch.cuda.manual_seed(seed)
    #多gpu
    torch.cuda.manual_seed_all(seed)
    np.random.seed(42)
    random.seed(42)
    
    # 直接使用cudnn中速度最快的算法，保证结果可重复
    # 不然cudnn会使用不同算法，导致结果不同
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    setup(rank, world_size, backend)

    gpu_id = rank 

    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")
        print("现在用的是cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    dataset = datasets.MNIST(root = "./data", train = True, download = True, transform = transform)

    total_samples = len(dataset)
    samples_per_process = total_samples // world_size
    start_idx = rank * samples_per_process
    end_idx = start_idx + samples_per_process

    subset = torch.utils.data.Subset(dataset, range(start_idx, end_idx))

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(subset, batch_size = 64, shuffle = True, generator = generator)

    print(f"Rank {rank} processing samples {start_idx} to {end_idx-1} ({samples_per_process} samples)")
    print(f"Rank {rank} effective batch size: 64, total distributed batch size: {64 * world_size}")

    model = NaiveModel().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    for param in model.parameters():
        dist.broadcast(param.data, src = 0)

    for group in optimizer.param_groups:
        for param in group['params']:
            if param in optimizer.state:
                for key, value in optimizer.state[param].items():
                    if torch.is_tensor(value):
                        dist.broadcast(value, src = 0)

    model.train()

    for epoch in range(1, 3):
        for batch_idx, (data, target) in enumerate(train_loader):
            # 平分数据训练
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            # 收集梯度并进行平均
            for param in model.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
                    param.grad.data /= world_size

            optimizer.step()

            if batch_idx % 50 == 0:
                print(
                    f"Rank {rank}, Epoch: {epoch} "
                    f"[{batch_idx * len(data)}/{len(train_loader.dataset)} "
                    f"({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}"
                )
    
    if rank == 0:
        torch.save(model.state_dict(), "naive_simple_model.pt")

    cleanup()

def main():
    world_size = 2
    backend = 'nccl'  
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    dataset = datasets.MNIST('../data', train=True, download=True, transform=transform)
    data_size = len(dataset)

    if data_size % world_size != 0:
        print(f"Warning: Data size {data_size} is not divisible by world size {world_size}")
        print(f"Some samples will be ignored to ensure equal distribution")
    
    print(f"Starting distributed training with {world_size} processes")
    print(f"Each process will handle {data_size // world_size} samples")
    print(f"Total samples: {data_size}")
    
    # 启动分布式训练
    spawn(train, args=(world_size, backend), nprocs=world_size, join=True)
    
    print("Distributed training completed!")

if __name__ == '__main__':
    main()


    

    
    

