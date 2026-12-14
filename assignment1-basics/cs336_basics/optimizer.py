from typing import Any
from collections.abc import Callable, Iterable

import torch
from torch import nn

class SGD(torch.optim.Optimizer):
    def __init__(self, params: Iterable[torch.Tensor] | Iterable[dict[str, Any]] | Iterable[tuple[str, torch.Tensor]], lr=1e-3) -> None:
        if lr < 0:
            raise ValueError(f"Invalid learning rate {lr}")
        defaults = {"lr" : lr}
        super().__init__(params, defaults)
        
    def step(self, closure: Callable | None=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                     continue
                
                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / ((t + 1) ** 0.5) * grad
                state["t"] = t+1
        return loss
    

class AdamW(torch.optim.Optimizer):
    def __init__(self, params: Iterable[torch.Tensor] | Iterable[dict[str, Any]] | Iterable[tuple[str, torch.Tensor]],lr:float=1e-3, betas:tuple[float, float] = (0.9, 0.99), eps:float=1e-8, weight_decay:float = 1e-2) -> None:
        defaults = {
            "lr" : lr,
            "betas" : betas,
            "eps" : eps,
            "weight_decay": weight_decay
        }
        super().__init__(params, defaults)
        
    def step(self, closure: Callable | None = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            beta1, beta2 = group["betas"]
            
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                
                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 1
                    state["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                
                p.data -= lr * weight_decay * p.data
                grad = p.grad.data
                alphat = lr * ((1 - beta2 ** state["t"]) ** 0.5) / (1 - beta1 ** state["t"])
                state["m"] = beta1 * state["m"] + (1 - beta1) * grad
                state["v"] = beta2 * state["v"] + (1 - beta2) * (grad ** 2)
                state["t"] += 1
                p.data -= alphat * state["m"] / (state["v"] ** 0.5 + eps)
                
            

if __name__ == "__main__":

    lrs = [1]
    for lr in lrs:
        weights = nn.Parameter(5 * torch.randn((10, 10), device=torch.device("cuda")))
        opt = SGD([weights], lr = lr)
        for _ in range(100000):
            opt.zero_grad()
            loss = (weights**2).mean()
            loss.backward()
            opt.step()
        print(loss.cpu().item())
        print("hahahah")