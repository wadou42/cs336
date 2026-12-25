import torch
from torch import nn as nn
from torch import Tensor as Tensor
from jaxtyping import Bool, Float, Int
import math
from collections.abc import Iterable
import numpy as np

def softmax(x:torch.Tensor, dim:int = -1)->torch.Tensor:
    x_type = x.dtype
    x = x.to(torch.float32)
    modified_x = x - torch.max(x, dim=dim, keepdim=True).values
    sum_exp = torch.sum(torch.exp(modified_x), dim=dim, keepdim=True)
    result = torch.exp(modified_x) / sum_exp
    return result.to(x_type)

def dot_production(Q:torch.Tensor, K:torch.Tensor, V:torch.Tensor, mask:torch.Tensor | None)->torch.Tensor:
    Q_K = torch.einsum("...nd, ...md -> ...nm", Q, K)
    Q_K_dk = Q_K / ((K.shape[-1]) ** 0.5)
    if mask is not None:
        mask = mask.to(dtype=torch.bool, device=Q_K_dk.device)
        Q_K_dk = Q_K_dk.masked_fill(~mask, float("-inf"))
    sf = softmax(Q_K_dk)
    result = torch.einsum("...nm, ...mv->...nv", sf, V)
    return result

def cross_entropy(input: torch.Tensor, target: Int[Tensor, " batch_size"]):
    input = input.reshape(-1, input.shape[-1]).to(torch.float32)
    target = target.reshape(-1).to(torch.long)
    max_eml = torch.max(input, dim=-1, keepdim=True)
    shifted_input = input - max_eml.values
    row = torch.arange(target.shape[0], device=input.device)
    # lg = -torch.log(torch.exp(shifted_input[row, target]) / torch.sum(torch.exp(shifted_input), dim=-1))
    lg = -shifted_input[row, target] + torch.log((torch.sum(torch.exp(shifted_input), dim=-1)))
    return lg.mean()

def get_cosine_lr_with_warmup(t:int, T_w: int, T_c: int, lr:float, lr_min)->float:
    if t < T_w:
        return lr * t / T_w
    elif T_w <= t and t < T_c:
        return lr_min + 0.5 * (1 - math.cos((1 - (t - T_w) / (T_c - T_w)) * math.pi)) * (lr - lr_min)
    else:
        return lr_min

def gradient_clipping(params:Iterable[nn.Parameter], max_l2_norm:float, eps:float = 1e-6):
    grads = [p.grad.detach() for p in params if p.grad is not None]
    if len(grads) > 0:
        total_norm = torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in grads]), ord=2)
    else:
        return 0.0

    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + eps)
        for g in grads:
            g.mul_(scale)
    return float(total_norm.item())


def data_loader(x:np.ndarray, batch_size:int, context_length:int, device:str="cuda:0"):
    random_start = np.random.randint(0, len(x) - context_length, size=(batch_size,))
    input = np.stack([x[i: i + context_length] for i in random_start])
    feature = np.stack([x[i + 1: i + context_length + 1] for i in random_start])

    x_tensor = torch.from_numpy(input).to(device=device, dtype=torch.long)
    y_tensor = torch.from_numpy(feature).to(device=device, dtype=torch.long)
    return x_tensor, y_tensor

def save_checkpoint(model:nn.Module, optimizer: torch.optim.Optimizer, iteration:int, out):
    model_state = model.state_dict()
    optimizer_stat = optimizer.state_dict()
    stat = {
        "model_state": model_state,
        "optimizer_stat": optimizer_stat,
        "iteration": iteration
    }
    torch.save(stat, out)

def load_checkpoint(src, model:nn.Module, optimizer:torch.optim.Optimizer|None):
    state = torch.load(src)
    model.load_state_dict(state["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer_stat"])
    return int(state["iteration"])

def SiLU(x:torch.Tensor):
    return x / (1 + torch.exp(-x))


def cal_weight_norm(model: nn.Module):
    assert isinstance(model, nn.Module)
    norm = torch.stack([
        p.detach().float().norm(2)
        for p in model.parameters()
    ]).norm(2)
    return float(norm)



if __name__ == "__main__":
    x = torch.range(0, 10, 1)
    print(softmax(x))


