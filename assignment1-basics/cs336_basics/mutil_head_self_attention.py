from typing import Any

import torch
from torch import nn as nn
import einops
from cs336_basics.functional import dot_production
from cs336_basics.util import get_device_default, get_dtype_default
from cs336_basics.rope import RoPE

class MultiHeadSelfAtteention(nn.Module):
    def __init__(self, d_model:int, head_nums:int, require_rope:bool = False, max_seq_len = 0, theta:float = 0.0, dtype=None, device=None, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.device = device or get_device_default()
        self.dtype = dtype or get_dtype_default()
        self.head_nums = head_nums
        self.require_rope = require_rope
        self.d_k = int(d_model / head_nums)
        self.d_v = int(d_model / head_nums)
        if require_rope:
            if max_seq_len <= 0 or theta <=0:
                raise ValueError(f"max_sqp_len and theta must greater than zero")
            self.max_seq_len = max_seq_len
            self.theta = theta
            self.rope = RoPE(theta=self.theta, d_k=self.d_k, max_seq_len=self.max_seq_len, device=self.device, dtype=self.dtype)
            

        self.WQ = nn.Parameter(torch.empty([head_nums * self.d_k, d_model], device=self.device, dtype=self.dtype))
        self.WK = nn.Parameter(torch.empty([head_nums * self.d_k, d_model], device=self.device, dtype=self.dtype))
        self.WV = nn.Parameter(torch.empty([head_nums * self.d_v, d_model], device=self.device, dtype=self.dtype))
        self.WO = nn.Parameter(torch.empty([d_model, head_nums * self.d_v], device=self.device, dtype=self.dtype))
        std_qk = (2 / (head_nums * self.d_k + d_model)) ** 0.5
        std_v = (2 / (head_nums * self.d_v + d_model)) ** 0.5
        nn.init.trunc_normal_(self.WQ, mean=0, std=std_qk, a=-3 * std_qk, b=3 * std_qk)
        nn.init.trunc_normal_(self.WK, mean=0, std=std_qk, a=-3 * std_qk, b=3 * std_qk)
        nn.init.trunc_normal_(self.WV, mean=0, std=std_v, a=-3 * std_v, b=3 * std_v)
        nn.init.trunc_normal_(self.WO, mean=0, std=std_v, a=-3 * std_v, b=3 * std_v)
        
    def forward(self, x:torch.Tensor, token_position=None)->torch.Tensor:
        x = x.to(device=self.device)
        if token_position is None:
            token_position = torch.range(0, self.max_seq_len, device=self.device, dtype=torch.int)
        weights = torch.cat([self.WQ, self.WK, self.WV], dim=-2)

        QKV = torch.einsum("...i, ...oi-> ...o", x, weights)

        Q, K, V = torch.chunk(QKV, 3, dim=-1)
 
        Q_I = einops.rearrange(Q, "... n (head d_q)->...  head n d_q", head=self.head_nums)
        K_I = einops.rearrange(K, "... n (head d_k)->...  head n d_k", head=self.head_nums)
        V_I = einops.rearrange(V, "... n (head d_v)->...  head n d_v", head=self.head_nums)
        seq_len = x.shape[-2]
        if self.require_rope:
            Q_I, K_I = self.rope(Q_I, token_position), self.rope(K_I, token_position)

        mask = torch.tril(torch.ones([seq_len, seq_len], dtype=torch.bool), diagonal=0)
        
        multi_head_result = dot_production(Q_I, K_I, V_I, mask=mask)
        multi_head_result = einops.rearrange(multi_head_result, "... head n d_v -> ... n (head d_v)")
        result = torch.einsum("...ni, ...oi-> ...no", multi_head_result, self.WO)
        return result
