from typing import Any

import torch
from torch import nn as nn
from cs336_basics.util import get_device_default, get_dtype_default

class RMSNorm(nn.Module):
    def __init__(self, d_model:int, eps:float = 1e-5, device:torch.device | None=None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        
        self.device = device or get_device_default()
        self.dtype = dtype or get_dtype_default()
        self.weight = nn.Parameter(torch.ones(d_model, device=self.device, dtype=self.dtype))
        
        
    def forward(self, x: torch.Tensor):
        x_type = x.dtype
        x = x.to(dtype=torch.float32, device=self.device)
        
        rms = torch.sqrt(torch.sum(torch.pow(x, 2).div(x.shape[-1]) , dim=-1)+ self.eps)
        rms = rms.unsqueeze(-1)
        
        x_div_rms = torch.div(x, rms)
        result = torch.einsum("...i, i->...i", x_div_rms, self.weight)
        result = result.to(x_type)
        return result