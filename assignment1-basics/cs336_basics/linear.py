from typing import Any

import torch

from torch import nn as nn
from cs336_basics.util import get_device_default

class Linear(nn.Module):
    def __init__(self, in_feature:int, out_feature:int, device:torch.device | None=None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.in_feature = in_feature
        self.out_feature = out_feature  
        self.device = device or get_device_default()
        self.dtype = dtype or torch.float32

        self.weight = nn.Parameter(
            torch.empty([out_feature, in_feature], device=self.device, dtype=self.dtype)
        )   
        std = (2 / (in_feature + out_feature)) ** 0.5
        nn.init.trunc_normal_(self.weight, 0, std=std, a = -3 * std, b=3 * std)
        
    def forward(self, X):
        X = X.to(device = self.device)
        return torch.einsum("...i, oi -> ...o", X, self.weight)