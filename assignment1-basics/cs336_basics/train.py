import json
import os

import torch
from torch import nn
from pathlib import Path
import numpy as np
import shutil
from datetime import datetime
from cs336_basics.tokenizer import TokenizerTrainer, Tokenizer
from cs336_basics.optimizer import AdamW
from cs336_basics.transformer import Transformer
from cs336_basics.functional import (
    data_loader,
    cross_entropy,
    get_cosine_lr_with_warmup,
    save_checkpoint,
    gradient_clipping,
    cal_weight_norm
)
from cs336_basics.util import get_logger

import matplotlib.pyplot as plt

# from cs336_basics.
import yaml


def register_hook(model: Transformer):
    activations = {}
    handles = []

    def get_hook(name:str):
        @torch.no_grad()
        def hook(model, input, output):
            x = output.float()
            activations[name] = x.square().mean().sqrt()
        return hook

    for i, layer in enumerate(model.layers):
        handle = layer.register_forward_hook(
            get_hook(f"block_{i}")
        )
        handles.append(handle)
    return activations, handles

class Train:
    def __init__(
        self,
        model: Transformer,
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
        val_data = np.memmap(self.cfg["dataset"]["embedded_val"], dtype=np.uint16)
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
        train_cfg = self.cfg["train"]
        self.logger.info(f"lr: {self.cfg["train"]["lr"]}, batch_szie: {self.cfg["train"]["batch_size"]}")
        train_loss = []
        valid_loss = []
        assert len(train_data) > train_cfg["context_length"], len(train_data)

        for step in range(1, 1 + train_cfg["steps"]):
            self.model.train()
            x, y = data_loader(
                train_data,
                batch_size=train_cfg["batch_size"],
                context_length=train_cfg["context_length"],
            )
            monitor_activation = step % self.cfg["train"]["activation_interval"] == 0
            if monitor_activation:
                raw_model = getattr(self.model, "_orig_mod", self.model)
                activations, handles = register_hook(raw_model)
                # activations, handles = register_hook(self.model)
            param = self.model.parameters()

            self.optimizer.zero_grad()
            try:
                pred = self.model(x)
            finally:
                if monitor_activation:
                    for h in handles:
                        h.remove()

            loss = cross_entropy(pred, y)
            loss.backward()
            gradient_norm = gradient_clipping(params=param, max_l2_norm=10)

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
                self.logger.info(f"step {step}: train_loss={loss.item():.4f}, valid_loss={valid_loss[-1]:.4f}, lr={lr:.5f}, gradient norm: {gradient_norm}")


            if monitor_activation:
                weight_norm = cal_weight_norm(self.model)
                activations = {k: round(v.item(), 3) for k, v in activations.items()}
                self.logger.info(f"step: {step}, activation：{json.dumps(activations)}, weight norm: {weight_norm:.3f}")

            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr
            self.optimizer.step()
        out_path = Path(self.cfg["train"]["weights_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw_model = getattr(self.model, "_orig_mod", self.model)

        save_checkpoint(model=raw_model, optimizer=self.optimizer, iteration=self.cfg["train"]["steps"], out=out_path)
        home_dir = out_path.parent.parent
        ts = f"{self.cfg["train"]["lr"]}_{self.cfg["train"]["batch_size"]}"
        result_dir = home_dir / "runs" / ts
        checkpoint = home_dir / "output" / "transformer_noraml.pt"
        loss_curve = home_dir / "loss_curve.png"
        # log_path = home_dir / "train.log"
        cfg_path = home_dir / "cs336_basics" / "config.yaml"

        result_dir.mkdir(parents=True, exist_ok=True)
        for f in [checkpoint, loss_curve]:
            if f.exists():
                shutil.move(f, result_dir / f.name)
        if cfg_path.exists():
            shutil.copy(cfg_path, result_dir / cfg_path.name)

        return valid_loss[-1]


    def _plot(
        self,
        train_loss,
        valid_loss,
        save_path="loss_curve.png",
        start_at_zero=False,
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



def init(config_path, lr:float|None = None, batch_size:int|None = None):
    with open(config_path, "r") as cfg_f:
        cfg = yaml.safe_load(cfg_f)

    if lr is not None:
        cfg["train"]["lr"] = lr
        cfg["train"]["lr_min"] = lr / 10

    if batch_size is not None:
        cfg["train"]["batch_size"] = batch_size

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

    # model = torch.compile(model)
    optimizer = AdamW(params=model.parameters(), lr=1e-3, betas=(0.9, 0.99))
    return Train(model=model, tokenizer=tokenizer, optimizer=optimizer, cfg=cfg)


if __name__ == "__main__":
    # batch_size = [32, 64, 128, 256]
    # lrs = [5e-3, 3.0e-3, 2e-3, 1e-3, 5e-4, 1.0e-4]
    batch_size = [256]
    lrs = [2e-3]
    for b in batch_size:
        for lr in lrs:
            train = init(config_path="cs336_basics/config.yaml", lr = lr, batch_size = b)
            loss = train.train()
            print(f"batch_size: {batch_size}, lr: {lr}, loss: {loss}")
