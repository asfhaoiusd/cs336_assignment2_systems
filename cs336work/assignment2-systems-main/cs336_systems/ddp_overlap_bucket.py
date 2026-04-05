"""
分桶异步 all_reduce 的简易 DDP 包装：反向传播时，某一桶内所有参数的梯度一旦就绪，
立即对该桶启动异步 all_reduce，使通信与后续（更靠前层）的梯度计算重叠。

使用前需已 dist.init_process_group；每个 iteration：forward → backward →
finish_gradient_synchronization() → optimizer.step()。
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class SimpleNet(nn.Module):
    """示例 MLP：784 → … → 10，用于 MNIST 风格输入，输出 log_softmax。"""

    def __init__(self, input_size=784, hidden_sizes=None, num_classes=10):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [256, 128]
        layer_sizes = [input_size] + hidden_sizes + [num_classes]
        self.layers = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))

    def forward(self, x):
        x = torch.flatten(x, 1)
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        x = self.layers[-1](x)
        return F.log_softmax(x, dim=1)


class DDPOverlapBucketed(nn.Module):
    """
    包装任意 nn.Module：
    - 构造时从 rank 0 广播参数，保证各进程初始权重一致；
    - 按桶注册梯度 hook，桶满后立刻异步 all_reduce（SUM），与剩余 backward 重叠；
    - 须在 optimizer.step() 前调用 finish_gradient_synchronization()，将缓冲区结果写回
      param.grad，并除以 world_size 得到平均梯度（与标准 DDP 一致）。
    """

    def __init__(self, module: nn.Module, bucket_size_mb: float):
        super().__init__()
        self.module = module
        self.bucket_size_bytes = int(bucket_size_mb * 1024 * 1024)
        # 每个元素：(异步 Work 句柄, 对应的桶下标)
        self.handles: list[tuple[dist.Work, int]] = []
        # 每桶：参数字典、扁平通信 buffer、各参数在 buffer 中的 [start, end)、就绪集合、是否已发起通信
        self.buckets: list[dict] = []
        self.world_size = dist.get_world_size()

        self._broadcast_parameters()
        self._create_buckets()
        self._register_hooks()

    def _broadcast_parameters(self) -> None:
        """多进程时由 rank 0 广播参数，单进程跳过。"""
        if self.world_size > 1:
            for param in self.module.parameters():
                dist.broadcast(param.data, src=0)

    def _create_buckets(self) -> None:
        """
        将需要梯度的参数按「反向前向顺序」装入桶：从输出侧参数往前扫。
        这样反向时先算完的层先凑满桶，能更早发起通信，重叠效果更好。
        每桶总元素字节数不超过 bucket_size_mb（最后一个桶可能更小）。
        """
        current_bucket_size = 0
        current_params: list[nn.Parameter] = []

        for p in reversed(list(self.module.parameters())):
            if not p.requires_grad:
                continue
            p_size = p.numel() * p.element_size()
            # 当前桶非空且加入 p 会超上限 → 封桶并开始新桶
            if current_params and p_size + current_bucket_size > self.bucket_size_bytes:
                self._finalize_bucket(current_params)
                current_bucket_size = 0
                current_params = []
            current_params.append(p)
            current_bucket_size += p_size

        if current_params:
            self._finalize_bucket(current_params)

    def _finalize_bucket(self, bucket_params: list[nn.Parameter]) -> None:
        """为桶分配连续 buffer，并记录每个参数在 buffer 中的切片区间，便于 pack/unpack。"""
        if not bucket_params:
            return
        buffer_size = sum(p.numel() for p in bucket_params)
        device = bucket_params[0].device
        dtype = bucket_params[0].dtype
        buffer = torch.zeros(buffer_size, device=device, dtype=dtype)

        offset = 0
        offsets: list[tuple[int, int]] = []
        for p in bucket_params:
            n = p.numel()
            offsets.append((offset, offset + n))
            offset += n

        self.buckets.append(
            {
                "params": bucket_params,
                "buffer": buffer,
                "offsets": offsets,
                "ready_params": set(),  # 本步 backward 中已收到 hook 的参数
                "triggered": False,  # 本步是否已对该桶启动 all_reduce，防止重复触发
            }
        )

    def _register_hooks(self) -> None:
        """
        每个参数一个 hook；当桶内最后一个参数的梯度算完时，触发 _launch_bucket_allreduce。
        hook 形参里的默认实参用于绑定 bucket_idx / 本参数 / 桶大小，避免 for 循环闭包错位。
        """
        for bucket_idx, bucket_info in enumerate(self.buckets):
            params = bucket_info["params"]
            n_params = len(params)
            for p in params:

                def hook_fn(
                    grad: torch.Tensor,
                    *,
                    _bidx: int = bucket_idx,
                    _param: nn.Parameter = p,
                    _n: int = n_params,
                ) -> None:
                    b = self.buckets[_bidx]
                    b["ready_params"].add(_param)
                    if len(b["ready_params"]) == _n and not b["triggered"]:
                        b["triggered"] = True
                        # 立刻异步通信，不把 all_reduce 推迟到整次 backward 结束，才能与后续计算重叠
                        self._launch_bucket_allreduce(_bidx)

                p.register_hook(hook_fn)

    def _launch_bucket_allreduce(self, bucket_idx: int) -> None:
        """把桶内各 param.grad 拷入扁平 buffer，再异步 SUM all_reduce。"""
        bucket_info = self.buckets[bucket_idx]
        buffer = bucket_info["buffer"]
        for p, (start, end) in zip(bucket_info["params"], bucket_info["offsets"], strict=True):
            if p.grad is not None:
                buffer[start:end].copy_(p.grad.reshape(-1))
            else:
                buffer[start:end].zero_()

        handle = dist.all_reduce(buffer, op=dist.ReduceOp.SUM, async_op=True)
        self.handles.append((handle, bucket_idx))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """新的一步训练开始前重置桶状态与未完成句柄，避免上一步状态泄漏。"""
        if self.world_size > 1:
            for b in self.buckets:
                b["triggered"] = False
                b["ready_params"].clear()
        self.handles.clear()
        return self.module(x)

    def finish_gradient_synchronization(self) -> None:
        """
        等待本步所有异步 all_reduce 完成；buffer 中为各 rank 梯度之和，除以 world_size
        得到平均梯度后写回各 param.grad。应在 backward 之后、optimizer.step() 之前调用。
        """
        for handle, bucket_idx in self.handles:
            handle.wait()
            bucket_info = self.buckets[bucket_idx]
            buffer = bucket_info["buffer"]
            buffer.div_(self.world_size)
            for p, (start, end) in zip(bucket_info["params"], bucket_info["offsets"], strict=True):
                if p.grad is not None:
                    p.grad.reshape(-1).copy_(buffer[start:end])

        self.handles.clear()
