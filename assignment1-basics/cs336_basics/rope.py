import torch
from torch import nn
from cs336_basics.util import get_device_default, get_dtype_default

class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, dtype=None) -> None:
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device or get_device_default()
        self.dtype = dtype or get_dtype_default()
        thetas = torch.arange(0, max_seq_len, device=self.device, dtype=self.dtype).unsqueeze(1) / torch.pow(theta, 2 * torch.arange(0, d_k // 2, device=self.device, dtype=self.dtype) / d_k).unsqueeze(0)
        sin_val = torch.sin(thetas)        
        cos_val = torch.cos(thetas)
        self.register_buffer("cos_buffer", cos_val, persistent=False)
        self.register_buffer("sin_buffer", sin_val, persistent=False)
        
        
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        x = x.to(device = self.device)
        token_positions = token_positions.to(device=self.device)
        cos = self.cos_buffer[token_positions].to(dtype=x.dtype, device=self.device)
        sin = self.sin_buffer[token_positions].to(dtype=x.dtype, device=self.device)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        out = torch.empty_like(x, device=self.device, dtype=self.dtype)
        out[..., 0::2] = out_even
        out[..., 1::2] = out_odd
        return out
        
        