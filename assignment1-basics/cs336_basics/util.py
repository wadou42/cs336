import torch


def get_device_default()->torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def get_dtype_default()->torch.dtype:
    return torch.float32

import logging
import sys, os
from pathlib import Path


def get_logger(
    name: str = "cs336",
    log_file: os.PathLike | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """创建并返回一个 logger。可重复调用，不会重复添加 handler。"""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger