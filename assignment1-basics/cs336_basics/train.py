import os

import torch
from torch import nn
from pathlib import Path
import numpy as np
from cs336_basics.tokenizer import TokenizerTrainer, Tokenizer
from cs336_basics.optimizer import AdamW
from cs336_basics.transformer import Transformer
from cs336_basics.functional import (
    data_loader,
    cross_entropy,
    get_cosine_lr_with_warmup,
    save_checkpoint,
    gradient_clipping,
)
from cs336_basics.util import get_logger

import matplotlib.pyplot as plt

# from cs336_basics.
import yaml


class Train:
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Tokenizer,
        optimizer: torch.optim.Optimizer,
        cfg: dict,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.cfg = cfg
        self.logger = get_logger()

    def eval(self, train_cfg):
        self.model.eval()
        valid_loss = []
        val_data = np.memmap(self.cfg["dataset"]["embedded_val"])
        for step in range(train_cfg["steps"] // 100):
            x, y = data_loader(
                val_data,
                batch_size=train_cfg["batch_size"],
                context_length=train_cfg["context_length"],
            )
            with torch.no_grad():
                pred = self.model(x)
                valid_loss.append(cross_entropy(pred, y).item())
        return sum(valid_loss) / len(valid_loss)
        
    def train(self):
        train_data = np.memmap(self.cfg["dataset"]["embedded_train"], dtype=np.uint16)
        data_size = len(train_data)
        print(data_size)
        # train_data = train_data[: int(data_size * 0.99)]
        # val_data = train_data[int(data_size * 0.99) :]
        train_cfg = self.cfg["train"]
        
        train_loss = []
        valid_loss = []
        assert len(train_data) > train_cfg["context_length"], len(train_data)
        for step in range(train_cfg["steps"]):
            self.model.train()
            x, y = data_loader(
                train_data,
                batch_size=train_cfg["batch_size"],
                context_length=train_cfg["context_length"],
            )
            param = self.model.parameters()
            
            self.optimizer.zero_grad()
            pred = self.model(x)
            loss = cross_entropy(pred, y)
            loss.backward()
            gradient_clipping(params=param, max_l2_norm=10)
            lr = get_cosine_lr_with_warmup(
                step,
                train_cfg["warmup_step"],
                train_cfg["steps"],
                train_cfg["lr"],
                train_cfg["lr_min"],
            )
            if step % self.cfg["train"]["train_interval"] == 0:
                train_loss.append(loss.item())
            if step % self.cfg["train"]["valid_interval"] == 0:
                valid_loss.append(self.eval(train_cfg=train_cfg))
                self._plot(train_loss, valid_loss)
                self.logger.info(f"step {step}: train_loss={loss.item():.4f}, valid_loss={valid_loss[-1]:.4f}, lr={lr:.4f}")
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr
            self.optimizer.step()
        out_path = Path(self.cfg["train"]["weights_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw_model = getattr(self.model, "_orig_mod", self.model)
        
        save_checkpoint(model=raw_model, optimizer=self.optimizer, iteration=self.cfg["train"]["steps"], out=out_path)
        
        


    def _plot(
        self,
        train_loss,
        valid_loss,
        save_path="loss_curve.png",
        start_at_zero=True,
    ):
        offset = 0 if start_at_zero else 1
        train_steps = [(i + offset) * self.cfg["train"]["train_interval"] for i in range(len(train_loss))]
        valid_steps = [(i + offset) * self.cfg["train"]["valid_interval"] for i in range(len(valid_loss))]

        plt.figure(figsize=(8, 4.5))
        if train_steps:
            plt.plot(train_steps, train_loss, label=f'Train Loss (every {self.cfg["train"]["train_interval"]} steps)')
        if valid_steps:
            plt.plot(
                valid_steps,
                valid_loss,
                marker="o",
                label=f'Valid Loss (every {self.cfg["train"]["valid_interval"]} steps)',
            )

        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.title("Training and Validation Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.close()
                


def init(config_path):
    with open(config_path, "r") as cfg_f:
        cfg = yaml.safe_load(cfg_f)
    model_cfg = cfg["model"]
    dataset_cfg = cfg["dataset"]
    if not Path(dataset_cfg["tokenizer_path"]).exists():
        print("[Init] Build the tokenizer...")
        tokenizer_trainer = TokenizerTrainer(
            input_path=dataset_cfg["train"],
            vocab_size=dataset_cfg["vocab_size"],
            special_tokens=dataset_cfg["special_tokens"],
        )

        vocab, merge = tokenizer_trainer.train()
        torch.save(
            {
                "vocab": vocab,
                "merge": merge,
            },
            dataset_cfg["tokenizer_path"],
        )
    else:
        print("[Skip] The dic of tokenizer is existed")

    tokenizer_state = torch.load(dataset_cfg["tokenizer_path"])

    tokenizer = Tokenizer(
        vocab=tokenizer_state["vocab"], merge=tokenizer_state["merge"]
    )

    if Path(dataset_cfg["embedded_train"]).exists():
        print("[Skip] The dataset has already been encoded")
    else:
        print(f"[Init] Encoding the dataset {dataset_cfg['embedded_train']}")
        tokenizer.encode_file(
            input_file=dataset_cfg["train"],
            output_file=dataset_cfg["embedded_train"],
        )

    if Path(dataset_cfg["embedded_val"]).exists():
        print("[Skip] The dataset has already been encoded")
    else:
        print(f"[Init] Encoding the dataset {dataset_cfg['embedded_val']}")
        tokenizer.encode_file(
            input_file=dataset_cfg["val"],
            output_file=dataset_cfg["embedded_val"],
        )
        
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
    
    model = torch.compile(model)
    optimizer = AdamW(params=model.parameters(), lr=1e-3, betas=(0.9, 0.99))
    return Train(model=model, tokenizer=tokenizer, optimizer=optimizer, cfg=cfg)


if __name__ == "__main__":
    train = init(config_path="cs336_basics/config.yaml")
    train.train()
