

from os import name
from re import S
from selectors import SelectorKey

import torch
from torch.utils.checkpoint import checkpoint as ckpt

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from torchgen import context

class Checkpoint_Transformer(BasicsTransformerLM):
    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, rope_theta: float | None = 10000, k:int = 0):
        super().__init__(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta)
        self.k = k
        
    def forward(self, x):
        if self.k == 0:
            return super().forward(x)
        
        _, sequence_length = x.size()
        # (batch size, sequence_length, d_model)
        embedded_tokens = self.token_embeddings(x)

        # (batch size, sequence_length, d_model)
        # x = self.positional_encoder(embedded_tokens, positions)
        x = embedded_tokens

        for i in range(0, len(self.layers), self.k):
            start, end = i, min(i + self.k, len(self.layers))
            def run_blocks(x, start=start, end=end):
                for j in range(start, end):
                    x = self.layers[j](x)
                return x
            x = ckpt(run_blocks, x, use_reentrant=False)
            # (batch size, sequence_length, d_model)
             
        # for layer in self.layers:
        #     # (batch size, sequence_length, d_model)
        #     x = layer(x)
        # (batch size, sequence_length, d_model)
        
        x = self.ln_final(x)
        # (batch size, sequence_length, vocab_size)
        logits = self.lm_head(x)
        return logits


def test():
    batch_size = 4
    seq_len = 2048

    device = "cuda"
    dtype = torch.bfloat16
    d_model, num_layers, num_heads, d_ff=2560, 32, 32, 10240
    vocab_size = 10000
    context_length = 2048
    model = Checkpoint_Transformer(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=10000,
        k=1,
    )
    model.to(device=device, dtype=dtype)
    for k in range(1, 2):
        model.k = k
        torch.cuda.reset_peak_memory_stats()

        
        token = torch.randint(0, vocab_size, (batch_size, context_length+1), device=device)
        x = token[:, :-1]
        y = token[:, 1:]
        logits = model(x)
        loss = cross_entropy(
            logits.flatten(0, 1),
            y.flatten()
        )

        loss.backward()

        torch.cuda.synchronize()

        peak_memory = torch.cuda.max_memory_allocated() / 1024**3

        print(f"k={k}, Peak Memory={peak_memory:.3f} GiB")

        del logits, loss
        model.zero_grad(set_to_none=True)
            
if __name__ == "__main__":
    test()