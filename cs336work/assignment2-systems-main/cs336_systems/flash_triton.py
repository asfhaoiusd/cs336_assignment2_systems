import torch
import math
import triton
import triton.language as tl


def _eager_attention_forward(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal: bool):
    """与 Triton forward 语义一致；在 D 过大、shared memory 装不下 tile 时使用。"""
    d = Q.shape[-1]
    scale = d**-0.5
    s = torch.matmul(Q, K.transpose(-2, -1)) * scale
    if is_causal:
        nq, nk = Q.shape[1], K.shape[1]
        rq = torch.arange(nq, device=Q.device, dtype=torch.long).view(1, nq, 1)
        rk = torch.arange(nk, device=Q.device, dtype=torch.long).view(1, 1, nk)
        s = torch.where(rq >= rk, s, torch.tensor(-1e6, device=s.device, dtype=s.dtype))
    L = torch.logsumexp(s, dim=-1).float()
    o = torch.matmul(torch.softmax(s, dim=-1), V)
    return o, L

@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0)
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides = (stride_oq, stride_od),
        offsets = (query_tile_index * Q_TILE_SIZE, 0),
        block_shape = (Q_TILE_SIZE, D),
        order = (1, 0)
    )

    # online_softmax
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape = (N_QUERIES, ),
        strides = (stride_lq,),
        offsets = (query_tile_index * Q_TILE_SIZE, ),
        block_shape = (Q_TILE_SIZE, ),
        order = (0,)
    )

    scaler = scale                    
    o_i = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)  # 输出累加器 (online softmax)
    l_i = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)    # 分母累加器 (sum of exp)
    m_i = tl.full((Q_TILE_SIZE,), float('-inf'), dtype=tl.float32)  # 当前最大值 (数值稳定)
    # ========== 加载 Q tile（当前线程块负责的查询）==========
    Q_i = tl.load(Q_block_ptr, boundary_check=(0, 1))   # shape: (Q_TILE_SIZE, D)
    # ========== Advance：计算需要多少个 K/V tile ==========
    T_k = tl.cdiv(N_KEYS, K_TILE_SIZE)   # 向上取整，K 维度分块数
    
    # 细细品味一下为什么要将k和v放在循环里面加载，而不是放在外面
    for j in range(T_k):
        k_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape = (D, N_KEYS),
            strides = (stride_kd, stride_kk),
            offsets = (0, j * K_TILE_SIZE),
            block_shape = (D, K_TILE_SIZE),
            order = (0, 1)
        )

        v_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape = (N_KEYS, D),
            strides = (stride_vk, stride_vd),
            offsets = (j * K_TILE_SIZE, 0),
            block_shape = (K_TILE_SIZE, D),
            order = (1, 0)
        )

        K_j = tl.load(k_block_ptr, boundary_check = (0, 1))
        V_j = tl.load(v_block_ptr, boundary_check = (0, 1))
        
        #中间矩阵的计算，q_i和k_j的点积和屁股后面的那个点积缩放因子
        # 注意这个q_i来自for外面，想想为什么
        S_ij = tl.dot(Q_i.to(tl.float32), K_j.to(tl.float32)) * scaler
        
        #这个是考虑了是否使用因果注意力
        if is_causal:
            # 用 reshape 做二维广播；避免 [:, None] 在部分 Triton 版本上导致后续 tl.dot 形状推断错乱
            q_lin = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            k_lin = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            mask = tl.reshape(q_lin, [Q_TILE_SIZE, 1]) >= tl.reshape(k_lin, [1, K_TILE_SIZE])
            S_ij = tl.where(mask, S_ij, float("-inf"))  # [Q_TILE_SIZE, K_TILE_SIZE]

        m_i_new = tl.maximum(m_i, tl.max(S_ij, axis=1))  # 变成[Q_TILE_SIZE, ]
        P_ij = tl.exp(S_ij - m_i_new[:, None])
        m_sclaer = tl.exp(m_i - m_i_new)
        # 注意这个l_i来自for外面
        l_i = m_sclaer * l_i + tl.sum(P_ij, axis = 1)
        # o_i 形状为 [Q_TILE_SIZE, D]，m_sclaer 为 [Q_TILE_SIZE]；必须升维成 [:, None]，
        # 否则当 D != Q_TILE_SIZE（如 D=128、tile=32）时广播会把 (32,) 对齐成 (1,32) 与 (32,128) 冲突
        o_i = o_i * m_sclaer[:, None] + tl.dot(P_ij, V_j.to(tl.float32))
        m_i = m_i_new

    # online softmax 输出：累加器 / 归一化因子
    o_i = o_i / l_i[:, None]
    # LSE trick 
    l_i = tl.log(l_i) + m_i
 
    tl.store(O_block_ptr, o_i.to(O_ptr.type.element_ty), boundary_check = (0, 1))
    tl.store(L_block_ptr, l_i.to(L_ptr.type.element_ty), boundary_check = (0, ))


class FlashAttentionFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal = False):
        batch_size, N_q, D = Q.shape
        _, N_k, _ = K.shape

        # make_block_ptr 的 block_shape 在多数 Triton 版本要求各维为 2 的幂（如 D=200 会编译失败）
        if D <= 0 or (D & (D - 1)) != 0:
            O_ptr, L_ptr = _eager_attention_forward(Q, K, V, is_causal)
            ctx.save_for_backward(Q, K, V, O_ptr, L_ptr)
            ctx.is_causal = is_causal
            return O_ptr

        # 大 D 时 Q/K/V 子块占 shared memory；tl.dot 又要求 tile 维 >= 16（见 Triton semantic.dot）。
        # 估算 fp32 主块：≈ Q_tile*D + D*K_tile + K_tile*D（与 32×32×D 爆显存时改为 16×16）。
        # 粗算略低于 Triton 实际占用（含 dot 临时量），阈值留余量避免 OutOfResources
        smem_est = lambda qt, kt: (qt * D + D * kt + kt * D) * 4
        if D <= 32:
            Q_TILE_SIZE, K_TILE_SIZE = 128, 128
        elif D <= 64:
            Q_TILE_SIZE, K_TILE_SIZE = 64, 64
        elif D <= 128:
            Q_TILE_SIZE, K_TILE_SIZE = 32, 32
        elif smem_est(32, 32) <= 90_000:
            Q_TILE_SIZE, K_TILE_SIZE = 32, 32
        else:
            Q_TILE_SIZE, K_TILE_SIZE = 16, 16

        if smem_est(Q_TILE_SIZE, K_TILE_SIZE) > 90_000:
            O_ptr, L_ptr = _eager_attention_forward(Q, K, V, is_causal)
            ctx.save_for_backward(Q, K, V, O_ptr, L_ptr)
            ctx.is_causal = is_causal
            return O_ptr

        T_q = math.ceil(N_q / Q_TILE_SIZE)
        O_ptr = torch.empty_like(Q)
        L_ptr = torch.empty((batch_size, N_q), dtype = torch.float32, device = Q.device)

        flash_fwd_kernel[(T_q, batch_size)](
            Q, K, V,
            O_ptr, L_ptr,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O_ptr.stride(0), O_ptr.stride(1), O_ptr.stride(2),
            L_ptr.stride(0), L_ptr.stride(1),
            N_q, N_k,
            D**(-0.5),
            D, Q_TILE_SIZE, K_TILE_SIZE,
            is_causal
        )
        ctx.save_for_backward(Q, K, V, O_ptr, L_ptr)
        ctx.is_causal = is_causal
        return O_ptr

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, O, L = ctx.saved_tensors
        device = grad_out.device

        dQ = torch.zeros_like(q)
        dK = torch.zeros_like(k)
        dV = torch.zeros_like(v)

        batch_size, N_q, d_model = q.shape
        _, N_k, _ = k.shape
        scale = d_model**(-0.5)

        def flash_bwd_kernel(Q, K, V, L, dO, is_causal):
            Qf = Q.float()
            Kf = K.float()
            Vf = V.float()
            dOf = dO.float()

            S = torch.matmul(Qf, Kf.transpose(-2, -1)) * scale
            if is_causal:
                nq, nk = Q.shape[1], K.shape[1]
                rq = torch.arange(nq, device=device, dtype=torch.long).view(1, nq, 1)
                rk = torch.arange(nk, device=device, dtype=torch.long).view(1, 1, nk)
                S = torch.where(
                    rq >= rk,
                    S,
                    torch.tensor(float("-inf"), device=device, dtype=S.dtype),
                )

            P = torch.exp(S - L.unsqueeze(-1))
            dV = torch.matmul(P.transpose(-2, -1), dOf)
            dP = torch.matmul(dOf, Vf.transpose(-2, -1))
            dS = P * (dP - torch.sum(dP * P, dim=-1, keepdim=True))
            if is_causal:
                nq, nk = Q.shape[1], K.shape[1]
                rq = torch.arange(nq, device=device, dtype=torch.long).view(1, nq, 1)
                rk = torch.arange(nk, device=device, dtype=torch.long).view(1, 1, nk)
                dS = torch.where(rq >= rk, dS, torch.zeros_like(dS))

            dQ = torch.matmul(dS, Kf) * scale
            dK = torch.matmul(dS.transpose(-2, -1), Qf) * scale

            return dQ, dK, dV

        dQ, dK, dV = flash_bwd_kernel(q, k, v, L, grad_out, ctx.is_causal)

        dQ = dQ.to(q.dtype)
        dK = dK.to(k.dtype)
        dV = dV.to(v.dtype)

        return dQ, dK, dV, None



