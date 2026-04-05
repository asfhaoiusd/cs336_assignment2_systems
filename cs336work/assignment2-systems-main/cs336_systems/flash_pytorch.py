import torch

class FlashAttentionFuncPytorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool):
        b, nq, d = q.shape
        nk = k.shape[1]
        scale = d**-0.5
        s = torch.matmul(q, k.transpose(-2, -1)) * scale
        if is_causal:
            rq = torch.arange(nq, device=q.device, dtype=torch.long).view(1, nq, 1)
            rk = torch.arange(nk, device=q.device, dtype=torch.long).view(1, 1, nk)
            s = torch.where(rq >= rk, s, torch.tensor(-1e6, device=s.device, dtype=s.dtype))
        l = torch.logsumexp(s, dim=-1)
        p = torch.softmax(s, dim=-1)
        o = torch.matmul(p, v)
        ctx.save_for_backward(q, k, v, p, l)
        ctx.is_causal = bool(is_causal)
        return o

    @staticmethod
    def backward(ctx, grad_o: torch.Tensor):
        q, k, v, p, l = ctx.saved_tensors
        scale = q.shape[-1] ** -0.5

        dv = torch.matmul(p.transpose(-2, -1), grad_o)
        dp = torch.matmul(grad_o, v.transpose(-2, -1))
        ds = p * (dp - torch.sum(dp * p, dim=-1, keepdim=True))

        if ctx.is_causal:
            nq, nk = q.shape[1], k.shape[1]
            rq = torch.arange(nq, device=q.device, dtype=torch.long).view(1, nq, 1)
            rk = torch.arange(nk, device=q.device, dtype=torch.long).view(1, 1, nk)
            ds = torch.where(rq >= rk, ds, torch.zeros_like(ds))

        dq = torch.matmul(ds, k) * scale
        dk = torch.matmul(ds.transpose(-2, -1), q) * scale

        return dq, dk, dv, None
