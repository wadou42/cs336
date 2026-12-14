from typing import Any

import torch
from torch import nn as nn
from cs336_basics.util import get_device_default, get_dtype_default

class Embedding(nn.Module):
    def __init__(self,num_embeddings:int, embedding_dim:int, device:torch.device|None =None, dtype:torch.dtype | None=None) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device or get_device_default()
        self.dtype = dtype or get_dtype_default()
        self.weight = nn.Parameter(torch.empty([num_embeddings, embedding_dim], device=self.device, dtype=self.dtype))
        nn.init.trunc_normal_(self.weight, a=-3, b=3)
        
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]