import torch
import os
import yaml

from cs336_basics.transformer import Transformer
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.functional import load_checkpoint

class Decoder:
    def __init__(self, config_file: str | os.PathLike) -> None:
        with open(config_file, "r") as cfg_f:
            self.cfg = yaml.safe_load(cfg_f)
        self.tokenizer = self._init_tokenizer()
        self.model = self._init_model()
        self.model.eval()
        self.end_word = self.tokenizer.encode("<|endoftext|>")[0]

    def _init_tokenizer(self):
        tokenizer_state = torch.load(self.cfg["dataset"]["tokenizer_path"])

        tokenizer = Tokenizer(
            vocab=tokenizer_state["vocab"], merge=tokenizer_state["merge"]
        )
        return tokenizer

    def _init_model(self):
        model_cfg = self.cfg["model"]

        model = Transformer(
            d_model=model_cfg["d_model"],
            d_ff=model_cfg["d_ff"],
            num_heads=model_cfg["num_heads"],
            theta=model_cfg["theta"],
            vocab_size=model_cfg["vocab_size"],
            context_length=model_cfg["context_length"],
            num_layers=model_cfg["num_layers"],
            device=torch.device(model_cfg["device"]),
            dtype=getattr(torch, model_cfg["dtype"]),
        )

        load_checkpoint(src="output/transformer.pt", model=model, optimizer=None)
        return model


    def decode(self, words: list|tuple)->str:
        return self.tokenizer.decode(words)

    def generate(self, words: str, max_len:int = 100, temperature:float = 1.0, p:float = 1) -> str:
        result = []
        encoded_word = self.tokenizer.encode(words=words)
        for _ in range(max_len):
            new_word = self.generate_next(words=encoded_word, temperature=temperature, p=p)
            if new_word == self.end_word:
                break
            result.append(new_word)
            encoded_word.append(new_word)
        return self.decode(tuple(result))


    def generate_next(self, words, temperature=1.0, p=1.0) -> int:
        temperature = max(temperature, 1e-8)
        device = torch.device(self.cfg["model"]["device"])
        x = torch.tensor([words[-self.cfg["model"]["context_length"]:]], dtype=torch.long, device=device)   # (1, seq_len)
        logits = self.model(x)[:, -1, :]                             # (1, vocab_size)

        if temperature == 0:
            return int(logits.argmax(dim=-1).item())

        probs = torch.softmax(logits / temperature, dim=-1)          # (1, V)

        if p < 1:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            mask = cumsum - sorted_probs >= p
            sorted_probs = sorted_probs.clone()
            sorted_probs[mask] = 0.0
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            sampled_sorted_idx = torch.multinomial(sorted_probs, num_samples=1)
            next_token = sorted_indices.gather(-1, sampled_sorted_idx)
        else:
            next_token = torch.multinomial(probs, num_samples=1)

        return int(next_token.item())

if __name__=="__main__":
    decoder = Decoder(config_file="/home/wanghongqi/workspace/cs336/assignment1-basics/cs336_basics/config.yaml")
    context = """Once upon a time there was a little boy named Ben. Ben loved to explore the world around him. He saw many amazing things, like beautiful vases that were on display in a store. One day, Ben was walking through the store when he came across a very special vase. When Ben saw it he was amazed! He said, “Wow, that is a really amazing vase! Can I buy it?” The shopkeeper smiled and said, “Of course you can. You can take it home and show all your friends how amazing it is!” So Ben took the vase home and he was so proud of it! He called his friends over and showed them the amazing vase. All his friends thought the vase was beautiful and couldn’t believe how lucky Ben was. And that’s how Ben found an amazing vase in the store!"""
    print(decoder.generate(context))