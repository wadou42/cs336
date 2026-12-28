from networkx import dominance_frontiers
import torch
from torch import nn
import math

from cs336_basics.model import TransformerBlock
from torch.utils.checkpoint import checkpoint as ckpt

batch_size = 4
seq_len = 2048
d_model = 1600
num_layers = 48

device = "cuda"
dtype = torch.bfloat16
d_model, num_layers, num_heads, d_ff=2560, 32, 32, 10240

block = TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, positional_encoder=None)
block = block.to(device=device, dtype=dtype)
block.train()

x = torch.randn(
    batch_size,
    seq_len,
    d_model,
    device=device,
    dtype=dtype,
    requires_grad=True
)

S = x.numel() * x.element_size()

# 排除模型参数和 buffer 占用的存储
excluded_ptrs = {
    t.untyped_storage().data_ptr()
    for t in list(block.parameters()) + list(block.buffers())
}

saved_storages = {}

def pack_hook(tensor):
    storage = tensor.untyped_storage()
    ptr = storage.data_ptr()

    # 排除参数以及重复保存的底层存储
    if ptr not in excluded_ptrs and ptr not in saved_storages:
        size = storage.nbytes()
        saved_storages[ptr] = size

        print(
            f"Shape: {str(tuple(tensor.shape)):25s} "
            f"Size: {size / 1024**2:.2f} MiB"
        )

    return tensor.detach()

def unpack_hook(tensor):
    return tensor

with torch.autograd.graph.saved_tensors_hooks(
    pack_hook, unpack_hook
):
    # y = ckpt(block, x, use_reentrant=False)
    y = block(x)

# 单个 Block 保存的激活值大小 A
A = sum(saved_storages.values())

print(f"S = {S / 1024**2:.2f} MiB")
print(f"A = {A / 1024**2:.2f} MiB")
print(f"A/S = {A / S:.2f}")

# 预测最优分组大小
optimal_k = math.sqrt(num_layers * S / A)

print(f"Theoretical optimal K = {optimal_k:.2f}")