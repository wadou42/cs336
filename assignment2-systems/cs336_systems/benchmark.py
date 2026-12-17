from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy
import torch
from timeit import default_timer

import os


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
        return torch.randint(0, self.vocab_size, (batch_size, self.context_length), device=self.device)

    def test_perf(self, warmup, round, mode="op", batch_size=32):
        assert mode in ["fw", "bw", "op"]
        # with torch.no_grad():
        for _ in range(warmup):
            x = self.generate_batch(batch_size=batch_size)
            y = self.generate_batch(batch_size=batch_size)
            pred = self.model.forward(x)
            loss = cross_entropy(pred, y)
            loss.backward()
            self.optimzer.step()

        t = []
        for _ in range(round):
            x = self.generate_batch(batch_size=batch_size)
            y = self.generate_batch(batch_size=batch_size)
            torch.cuda.synchronize()
            s = default_timer()
            pred = self.model.forward(x)
            if mode == "fw":
                torch.cuda.synchronize()
                t.append(default_timer() - s)
            self.optimzer.zero_grad()
            loss = cross_entropy(pred, y)
            loss.backward()
            if mode == "bw":
                torch.cuda.synchronize()
                t.append(default_timer() - s)
            self.optimzer.step()
            if mode == "op":
                torch.cuda.synchronize()
                t.append(default_timer() - s)
        return sum(t) / len(t)
    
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
        
        torch.cuda.synchronize()
        torch.cuda.memory._record_memory_history(max_entries=1000000)
        if mode == "fw":
            pred = self.model.forward(x)
            fname = "forward_memory.pickle"
            peak = torch.cuda.max_memory_allocated()  # 字节
            peak_reserved = torch.cuda.max_memory_reserved()  # 缓存分配器保留的峰值
            print(f"peak allocated: {peak / 1e9:.3f} GB, peak reserved: {peak_reserved / 1e9:.3f} GB")

        elif mode == "bw":
            pred = self.model.forward(x)
            self.optimzer.zero_grad()
            loss = cross_entropy(pred, y)
            loss.backward()
            peak = torch.cuda.max_memory_allocated()  # 字节
            peak_reserved = torch.cuda.max_memory_reserved()  # 缓存分配器保留的峰值
            print(f"peak allocated: {peak / 1e9:.3f} GB, peak reserved: {peak_reserved / 1e9:.3f} GB")
            fname = "backward_memory.pickle"

        else:
            pred = self.model.forward(x)
            self.optimzer.zero_grad()
            loss = cross_entropy(pred, y)
            loss.backward()
            self.optimzer.step() 
            peak = torch.cuda.max_memory_allocated()  # 字节
            peak_reserved = torch.cuda.max_memory_reserved()  # 缓存分配器保留的峰值
            print(f"peak allocated: {peak / 1e9:.3f} GB, peak reserved: {peak_reserved / 1e9:.3f} GB")
            fname = "optimizer_memory.pickle"    
        torch.cuda.synchronize()  
        torch.cuda.memory._dump_snapshot(os.path.join("output/memory", fname))
        torch.cuda.memory._record_memory_history(enabled=None)

if __name__ == "__main__":
    mode = "medium"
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
        
    benchmark = Benchmark(
        device=torch.device("cuda:0"),
        vocab_size=10000,
        context_length=1024,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=10000
    )

    benchmark.test_memory(warmup=0, mode="op", batch_size=4)
    benchmark.test_memory(warmup=5, mode="fw", batch_size=4)
    benchmark.test_memory(warmup=5, mode="bw", batch_size=4)