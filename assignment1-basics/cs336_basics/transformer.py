from typing import Any

import torch
from torch import nn as nn
from cs336_basics.rms_norm import RMSNorm
from cs336_basics.mutil_head_self_attention import MultiHeadSelfAtteention
from cs336_basics.swiGLU import SwiGLU
from cs336_basics.util import get_device_default
from cs336_basics.embedding import Embedding
from cs336_basics.functional import softmax
from cs336_basics.linear import Linear
from cs336_basics.rms_norm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_heads: int,
        theta: float,
        max_seq_len: int,
        device: torch.device | None,
        dtype: torch.dtype | None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.device = device or get_device_default()
        self.dtype = dtype 
        self.ln1 = RMSNorm(d_model=d_model, device=self.device, dtype=self.dtype)
        self.attn = MultiHeadSelfAtteention(
            d_model=d_model,
            head_nums=num_heads,
            # require_rope=True,
            require_rope=False,
            theta=theta,
            max_seq_len=max_seq_len,
            dtype=self.dtype,
            device=self.device,
        )
        self.ln2 = RMSNorm(d_model=d_model, device=self.device, dtype=self.dtype)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, device=self.device, dtype=self.dtype)


    def forward(self, x):
        x = x.to(device=self.device)
        mha_x = self.attn(
            self.ln1(x), token_position=torch.arange(0, x.shape[-2], device=self.device)
        )
        x = x + mha_x
        ff_x = self.ffn(self.ln2(x))
        x = x + ff_x
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_heads: int,
        theta: float,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        device: torch.device | None,
        dtype: torch.dtype | None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.device = device
        self.dtype = dtype
        self.token_embeddings = Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                d_ff=d_ff,
                num_heads=num_heads,
                theta=theta,
                max_seq_len=context_length,
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(num_layers)
        ])
        self.ln_final = RMSNorm(d_model=d_model, device=self.device, dtype=self.dtype)
        self.lm_head = Linear(in_feature=d_model, out_feature=vocab_size)
        
        
    def forward(self, x):
        embed = self.token_embeddings(x)
        for block in self.layers:
            embed = block(embed)
        
        norm_x = self.ln_final(embed)
        return self.lm_head(norm_x)
        # result = softmax(self.lm_head(norm_x), i = -1)
        # return result
        