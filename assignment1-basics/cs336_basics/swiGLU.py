from typing import Any

import torch
from torch import nn as nn

from cs336_basics.util import get_device_default, get_dtype_default

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device:torch.device | None=None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        
        self.device = device or get_device_default()
        self.dtype = dtype or get_dtype_default()
        self.weight1 = nn.Parameter(torch.empty([d_ff, d_model], dtype=self.dtype, device=self.device))
        self.weight2 = nn.Parameter(torch.empty([d_model, d_ff], dtype=self.dtype, device=self.device))
        self.weight3 = nn.Parameter(torch.empty([d_ff, d_model], dtype=self.dtype, device=self.device))
        std = (2 / (d_ff + d_model)) ** 0.5
        nn.init.trunc_normal_(self.weight3, mean=0, std=std, a=-3 * std, b = 3 * std)
        nn.init.trunc_normal_(self.weight2, mean=0, std=std, a=-3 * std, b = 3 * std)
        nn.init.trunc_normal_(self.weight1, mean=0, std=std, a=-3 * std, b = 3 * std)
        
        
    def forward(self, x):
        x = x.to(device=self.device, dtype=self.dtype)
        w1_x = torch.einsum("...i, oi -> ...o", x, self.weight1)
        silu_w1x = w1_x * torch.sigmoid(w1_x)
        w3_x = torch.einsum("...i, oi -> ...o", x, self.weight3)
        silu_w1x_w3_x = silu_w1x * w3_x
        ffn_x = torch.einsum("...o, io -> ...i", silu_w1x_w3_x, self.weight2)
        return ffn_x
    

