from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy
import torch
from timeit import default_timer

import os, math

import torch.cuda.nvtx as nvtx
from einops import einsum, rearrange
from cs336_basics.nn_utils import softmax
import cs336_basics
from jaxtyping import Bool, Float, Int
from torch import Tensor

class Benchmark:
    def __init__(self,
                 device: torch.device,
                 vocab_size: int,
                 context_length: int,
                 d_model: int,
                 num_layers: int,
                 num_heads: int,
                 d_ff: int,
                 rope_theta: float | None = 10_000.0
                 ) -> None:
        self.device = device
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta,
        self.model = self._init_model(vocab_size=vocab_size, context_length=context_length, d_model=d_model,
                                      num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, rope_theta=rope_theta)
        self.optimzer = AdamW(self.model.parameters())
        self.xxx = torch.randint(0, self.vocab_size, (4, self.context_length), device=self.device)
        # self.yyy = self.generate_batch(batch_size=32)

    def _init_model(self,
                    vocab_size: int,
                    context_length: int,
                    d_model: int,
                    num_layers: int,
                    num_heads: int,
                    d_ff: int,
                    rope_theta: float | None = 10_000.0,
                    ):
        model = BasicsTransformerLM(vocab_size=vocab_size, context_length=context_length, d_model=d_model,
                                    num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, rope_theta=rope_theta)
        model.to(device=self.device)
        return model

    def generate_batch(self, batch_size):
        return self.xxx
        # return torch.randint(0, self.vocab_size, (batch_size, self.context_length), device=self.device)

    @nvtx.range("test perf")
    def test_perf(self, warmup, round, mode="op", batch_size=32):
        assert mode in ["fw", "bw", "op"]
        for _ in range(warmup):
            x = self.generate_batch(batch_size=batch_size)
            y = self.generate_batch(batch_size=batch_size)
            pred = self.model.forward(x)
            loss = cross_entropy(pred, y)
            loss.backward()
            self.optimzer.step()
        self.optimzer.zero_grad(set_to_none=True)

        t = []
        for _ in range(round):
            x = self.generate_batch(batch_size=batch_size)
            y = self.generate_batch(batch_size=batch_size)
            torch.cuda.synchronize(self.device)
            s = default_timer()
            if mode == "fw":
                with nvtx.range("forward"):
                    pred = self.model.forward(x)
                    
                t.append(default_timer() - s)
                torch.cuda.synchronize(self.device)
                continue

            if mode == "bw":
                with nvtx.range("forward"):
                    pred = self.model.forward(x)
                with nvtx.range("backward"):
                    self.optimzer.zero_grad()
                    loss = cross_entropy(pred, y)
                    loss.backward()
                torch.cuda.synchronize(self.device)
                t.append(default_timer() - s)
                continue 
            
            if mode == "op":
                with nvtx.range("forward"):
                    pred = self.model.forward(x)
                with nvtx.range("backward"):
                    self.optimzer.zero_grad()
                    loss = cross_entropy(pred, y)
                    loss.backward()
                with nvtx.range("optimizer"):
                    self.optimzer.step()
                torch.cuda.synchronize(self.device)
                t.append(default_timer() - s)
        d = {
            "fw": "forward",
            "bw": "forward + backwards",
            "op": "forward + backwards + optimizer"
        }
        print(f"{d[mode]}: {(sum(t) / len(t)):.5f}")
        return sum(t) / len(t), pred
    
    def test_memory (self, warmup, mode="op", batch_size=32):
        assert mode in ["fw", "bw", "op"]
        # for _ in range(warmup):
        #     x = self.generate_batch(batch_size=batch_size)
        #     y = self.generate_batch(batch_size=batch_size)
        #     pred = self.model.forward(x)
        #     self.optimzer.zero_grad()
        #     loss = cross_entropy(pred, y)
        #     loss.backward()
        #     self.optimzer.step()

        x = self.generate_batch(batch_size=batch_size)
        y = self.generate_batch(batch_size=batch_size)
        
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.memory._record_memory_history(max_entries=1000000, device=self.device, clear_history=True)
        if mode == "fw":
            pred = self.model.forward(x)
            fname = "forward_memory.pickle"
            peak = torch.cuda.max_memory_allocated(self.device)  # 字节
            peak_reserved = torch.cuda.max_memory_reserved(self.device)  # 缓存分配器保留的峰值
            print(f"peak allocated: {peak / 1e9:.3f} GB, peak reserved: {peak_reserved / 1e9:.3f} GB")

        elif mode == "bw":
            pred = self.model.forward(x)
            self.optimzer.zero_grad()
            loss = cross_entropy(pred, y)
            loss.backward()
            peak = torch.cuda.max_memory_allocated(self.device)  # 字节
            peak_reserved = torch.cuda.max_memory_reserved(self.device)  # 缓存分配器保留的峰值
            print(f"peak allocated: {peak / 1e9:.3f} GB, peak reserved: {peak_reserved / 1e9:.3f} GB")
            fname = "backward_memory.pickle"

        else:
            pred = self.model.forward(x)
            self.optimzer.zero_grad()
            loss = cross_entropy(pred, y)
            loss.backward()
            self.optimzer.step() 
            peak = torch.cuda.max_memory_allocated(self.device)  # 字节
            peak_reserved = torch.cuda.max_memory_reserved(self.device)  # 缓存分配器保留的峰值
            print(f"peak allocated: {peak / 1e9:.3f} GB, peak reserved: {peak_reserved / 1e9:.3f} GB")
            fname = "optimizer_memory.pickle"    
        torch.cuda.synchronize(self.device)  
        torch.cuda.memory._dump_snapshot(os.path.join("output/memory", fname))
        torch.cuda.memory._record_memory_history(enabled=None)

def get_parameter(mode: str)->tuple:
    if mode == "small":
        d_model, num_layers, num_heads, d_ff=768, 12, 12, 3076
    elif mode == "medium":
        d_model, num_layers, num_heads, d_ff=1024, 24, 16, 4096
    elif mode == "large":
        d_model, num_layers, num_heads, d_ff=1280, 36, 20, 5120
    elif mode == "xl":
        d_model, num_layers, num_heads, d_ff=2560, 10240, 32, 32
    else:
        d_model, num_layers, num_heads, d_ff=768, 12, 12, 3076
    return d_model, num_layers, num_heads, d_ff

from time import sleep

def annotated_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys    d_k"],
    V: Float[Tensor, " ... keys    d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """Scaled dot-product attention.

    This function implements Eq. 1 of the Transformer paper.

    Args:
        Q: Tensor of queries, may have any number of leading dimensions.
        K: Tensor of keys, sharing leading dimensions with Q.
        V: Tensor of values, sharding leading dimensions with Q and K.
        mask: An (optional) mask of shape (..., seq_len, seq_len).
            Attention scores for positions with a mask value of `False` should
            be masked out, i.e., not affect the softmaxed attention probabilities.

    Returns:
        torch.FloatTensor of shape (..., seq_len, value_dimension)
        with the output of running your scaled dot product attention
        implementation with the provided key, query, and value tensors.
    """

    d_k = K.shape[-1]
    with nvtx.range("matrix multiplication "):
        attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)

    if mask is not None:
        attention_scores = torch.where(mask, attention_scores, float("-inf"))

    with nvtx.range("softmax "):
        attention_weights = softmax(attention_scores, dim=-1)  # Softmax over the key dimension
    with nvtx.range("matrix multiplication "):
        result = einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")
    return result


cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention

if __name__ == "__main__":
    # modes = ["samll", "medium", "large", "xl"]
    # modes = ["samll", "medium", "large"]
    modes = ["large"]
    # context_length = [512, 1024]
    context_length = [512]
    
    for mode in modes:
        for context_len in context_length:
            d_model, num_layers, num_heads, d_ff = get_parameter(mode=mode)

            benchmark = Benchmark(
                device=torch.device("cuda:1"),
                vocab_size=10000,
                context_length=context_len,
                d_model=d_model,
                num_layers=num_layers,
                num_heads=num_heads,
                d_ff=d_ff,
                rope_theta=10000
            )
            warmup = 0
            round = 1
            # t1, pred1 = benchmark.test_perf(warmup=warmup, round=round, mode="bw", batch_size=1)
            # with torch.autocast(device_type="cuda", dtype=torch.float16):
            #     t2, pred2 = benchmark.test_perf(warmup=warmup, round=round, mode="bw", batch_size=1)
            # print(torch.sum(torch.abs(pred2 - pred1)))
        # benchmark.test_perf(warmup=warmup, round=round, mode="op", batch_size=4)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                benchmark.test_memory(warmup=warmup, mode="fw", batch_size=4)

                # benchmark.test_memory(warmup=warmup, mode="bw", batch_size=4)
                
                benchmark.test_memory(warmup=warmup, mode="op", batch_size=4)
