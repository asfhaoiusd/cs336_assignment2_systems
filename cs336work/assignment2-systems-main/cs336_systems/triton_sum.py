"""
Triton 内核：对二维输入 x 与一维权向量 w 做逐行加权求和。

数学上：out[i] = sum_j x[i, j] * w[j]（与 (x @ w) 当 x 为 [N, D]、w 为 [D] 时等价）。

本文件还包含 torch.autograd.Function 封装，用于在 PyTorch 里反向传播。
"""
import torch
import triton
import triton.language as tl
import einops
from torch import device


# -----------------------------------------------------------------------------
# Forward：按行分块 + 在 D 维上分块规约，避免一次加载整行过长向量
# -----------------------------------------------------------------------------
@triton.jit
def weighted_sum_forward(
        x_ptr, w_ptr, out_ptr,
        x_stride_row, x_stride_dim,
        weight_stride_dim,
        output_stride_row,
        ROWS, D,
        ROWS_TILE_SIZE, D_TILE_SIZE
):
    # 一维 grid：第 pid 个 program 负责若干连续行（tile）
    row_idx = tl.program_id(0)

    # block_ptr：描述当前 program 在全局张量上的子块形状与步长，便于沿 D 维滑动窗口
    x_block_start = tl.make_block_ptr(
        x_ptr,
        shape=(ROWS, D,),
        strides=(x_row_stride, x_stride_dim),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE),
        order=(1, 0),
    )

    weight_block_start = tl.make_block_ptr(
        w_ptr,
        shape = (D,),
        strides = (weight_stride_dim,),
        offsets = (0,),
        block_shape = (D_TILE_SIZE,),
        order = (0,),
    )

    output_block_start = tl.make_block_ptr(
        out_ptr,
        shape = (ROWS,),
        strides = (output_stride_row,),
        offsets = (row_tile_idx * ROWS_TILE_SIZE,),
        block_shape = (ROWS_TILE_SIZE,),
        order = (0,),
    )

    # 每个输出行一个累加器；在 D 维分块上不断加上 (x_tile * w_tile) 的行和
    output = tl.zeros((ROWS_TILE_SIZE,), dtype=tl.float32)

    for i in range(tl.cdiv(D, D_TILE_SIZE)):
        # boundary_check + zero padding：D 不能整除 D_TILE_SIZE 时越界位置读 0
        row = tl.load(x_block_ptr, boundary_check = (0, 1), padding_option = "zero")
        weight = tl.load(weight_block_ptr, boundary_check = (0, 1), padding_option = "zero")
        # weight 广播到 [ROWS_TILE_SIZE, D_TILE_SIZE]，按行求和得到本块对每行的贡献
        output += tl.sum(row * weight[None, :], axis = 1)
        x_block_ptr = x_block_ptr.advance((0, D_TILE_SIZE))
        weight_block_ptr = weight_block_ptr.advance((D_TILE_SIZE))

    # 写回本 tile 对应的 out 行
    tl.store(output_block_ptr, output, boundary_check = (0, ))


# -----------------------------------------------------------------------------
# Autograd：把任意 leading batch 维展平成二维 [N, D]，再调用上面的 forward 内核
# -----------------------------------------------------------------------------
class WeightedSumFunc(torch.autograd.Function):
@staticmethod
     def forward(ctx, x, weight):
         # D：最后一维特征长度；内核里把 x 视为 [num_rows, D]
         D, weight = x.shape[-1], x.shape[:-1]

         input_shape = x.shape
         # 展平 (...)，便于用二维 contiguous stride 调用 Triton
         x = rearrange(x, "... D -> (...) D")
         ctx.save_for_backward(x, weight)

         assert len(weight.shape) == 1 and weight.shape[0] == D
         assert x.is_cuda and weight.is_cuda
         assert x.is_contiguous()

         # D_TILE_SIZE 取 2 的幂便于对齐；ROWS_TILE_SIZE 为每个 program 处理的行数
         ctx.D_TILE_SIZE = triton.next_power_of_2(D)
         ctx.ROWS_TILE_SIZE = 16
         ctx.input_shape = input_shape

         y = torch.empty(output_dim, device = x.device)

         n_rows = y.numel()

         # grid：ceil(n_rows / ROWS_TILE_SIZE) 个 program，各负责一块连续行
         weighted_sum_forward[(cdiv(n_rows, ctx.ROWS_TILE_SIZE),)](
                x, weight,
                y,
                x.stride(0), x.stride(1),
                weight.stride(0),
                y.stride(0),
                ROWS = n_rows, D = D,
                ROWS_TILE_SIZE = ctx.ROWS_TILE_SIZE, D_TILE_SIZE = ctx.D_TILE_SIZE,
         )
        return y.view(input_shape[:-1])

# -----------------------------------------------------------------------------
# Backward：
#   dL/dx[i,j] = dL/dout[i] * w[j]
#   dL/dw[j]   = sum_i dL/dout[i] * x[i,j]
# partial_grad_weight 按行 tile 存局部梯度，host 上再 sum 得到完整 grad_w
# -----------------------------------------------------------------------------
@triton.jit
def weighted_sum_backward(
    x_ptr, weight_ptr, # Input
    grad_output_ptr, # Grad input
    grad_x_ptr, partial_grad_weight_ptr, # Grad outputs
    stride_xr, stride_xd,
    stride_wd,
    stride_gr,
    stride_gxr, stride_gxd,
    stride_gwb, stride_gwd,
    NUM_ROWS, D,
    ROWS_TILE_SIZE: tl.constexpr, D_TILE_SIZE: tl.constexpr,    
):
    # 当前 program 对应的「行 tile」索引；n_row_tiles 用于 partial grad 在「行块」维上的布局
    rov_tile_idx = tl.program_id(0)
    n_row_tiles = tl.num_programs(0)
    
    # grad_output：本 tile 内各行的标量梯度，形状逻辑上为 [ROWS_TILE_SIZE]
    grad_output_block_ptr = tl.make_block_ptr(
        grad_output_ptr,
        shape = (NUM_ROWS,),
        strides = (stride_gr,),
        offsets = (row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape = (ROWS_TILE_SIZE, D_TILE_SIZE),
        order = (0,),
    )

    # 与 forward 相同：按 [ROWS_TILE_SIZE, D_TILE_SIZE] 在 x 上滑动
    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape = (NUM_ROWS, D,),
        strides = (stride_xr, stride_xd),
        offsets = (row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape = (ROWS_TILE_SIZE, D_TILE_SIZE),
        order = (1, 0),
    )

    # w 仍按长度 D 分块加载；与 x 的列块对齐
    weight_block_ptr = tl.make_block_ptr(
        weight_x_ptr,
        shape = (NUM_ROWS, D,),
        strides = (stride_vd, ),
        offsets = (0,),
        block_shape = (D_TILE_SIZE,),
        order = (0,),
    )

    # grad_x 与 x 同形状子块，一行对一行写回
    grad_x_block_ptr = tl.make_block_ptr(
        grad_x_ptr,
        shape = (NUM_ROWS, D),
        strides = (stride_gxr, stride_gxd),
        offsets = (row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape = (ROWS_TILE_SIZE, D_TILE_SIZE),
        order = (1, 0),
    )

    # 每个行 tile 对 w 贡献一部分梯度，形状 [n_row_tiles, D]，最后再规约
    partial_grad_weight_block_ptr = tl.make_block_ptr(
        partial_grad_weight_ptr,
        shape = (n_row_tiles ,D),
        strides = (stride_gwb, stride_gwd),
        offsets = (row_tile_idx, 0),
        block_shape = (1, D_TILE_SIZE),
        order = (0,),
    )
    

    for i in range(tl.cdiv(D, D_TILE_SIZE)):
        grad_output = tl.load(grad_output_block_ptr, boundary_check = (0, ), padding_option = "zero")
        weight = tl.load(weight_block_ptr, boundary_check = (0, ), padding_option = "zero")
        # 链式法则：d(x*w)/dx = w；按行广播 grad_output 得到 grad_x 子块
        # 利用广播机制进行外积运算（grad_output[:, None] * weight[None, :]）
        grad_x_row = grad_output[:, None] * weight[None, :]
        tl.store(grad_x_block_ptr, grad_x_row, boundary_check = (0, 1))
        row = tl.load(x_block_ptr, boundary_check = (0, 1), padding_option = "zero")
        # dL/dw[j] 对本 tile 的贡献：对行维求和 sum_i grad_out[i] * x[i, j]
        grad_weight_row = tl.sum(row * grad_output[:, None], axis = 0, keepdim = True)
        tl.store(partial_grad_weight_block_ptr, grad_weight_row, boundary_check = (1, ))

        x_block_ptr = x_block_ptr.advance(0, D_TILE_SIZE)
        weight_block_ptr = weight_block_ptr.advance((D_TILE_SIZE, ))
        partial_grad_weight_block_ptr = partial_grad_weight_block_ptr.advance((0, D_TILE_SIZE))
        grad_output_block_ptr = grad_output_block_ptr.advance((0, D_TILE_SIZE))
        
        