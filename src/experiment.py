import hashlib
import json
import math
import os
import random
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Config:
    experiment: str
    protocol: str
    model: str
    epochs: int
    lr: float
    weight_decay: float
    batch_size: int = 128
    warmup_fraction: float = 0.05
    amp: bool = True
    use_pos: bool = True

    def __post_init__(self):
        if self.experiment not in {"pilot", "E0", "E1"}:
            raise ValueError("Experiment must be pilot, E0 or E1")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", self.protocol):
            raise ValueError("Protocol must contain only letters, digits, underscores or hyphens")
        if self.model not in {"vit", "resnet18"}:
            raise ValueError("Model must be vit or resnet18")
        if self.epochs < 1 or not 1 <= self.batch_size <= 4500:
            raise ValueError("Expected positive epochs and a batch size between 1 and 4500")
        if not math.isfinite(self.lr) or not math.isfinite(self.weight_decay) or self.lr <= 0 or self.weight_decay < 0:
            raise ValueError("Expected a positive learning rate and nonnegative weight decay")
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError("Warmup fraction must be in [0, 1)")
        if not self.use_pos and self.model != "vit":
            raise ValueError("Only ViT supports removing positional embeddings")


def source_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_id():
    digest = hashlib.sha256()
    for name in ("data.py", "experiment.py", "models.py", "train.py"):
        digest.update(Path(__file__).with_name(name).read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def run_id(config, fraction, seed, split, source, environment, workers):
    identity = json.dumps([config, fraction, seed, split, source, environment, workers], sort_keys=True)
    fingerprint = hashlib.sha256(identity.encode()).hexdigest()[:12]
    prefix = f"{config['model']}_f{fraction * 100:03.0f}_s{seed}_{config['experiment']}_{config['protocol']}"
    return f"{prefix}_{fingerprint}"


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        try:
            writer(temp)
            temp.close()
            os.replace(temp.name, path)
        finally:
            temp.close()
            if os.path.exists(temp.name):
                os.unlink(temp.name)


def save_json(path, data):
    atomic_write(path, lambda stream: stream.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode()))


def save_checkpoint(path, state):
    atomic_write(path, lambda stream: torch.save(state, stream))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng(device):
    name, keys, position, has_gauss, cached_gauss = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, cached_gauss),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def learning_rate(step, total_steps, peak, warmup_fraction):
    warmup = int(total_steps * warmup_fraction)
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup - 1)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizer(model, config):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        group = no_decay if parameter.ndim < 2 or name in {"cls", "pos"} else decay
        group.append(parameter)
    return torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config.lr, weight_decay=config.weight_decay, fused=next(model.parameters()).is_cuda,
    )


@torch.inference_mode()
def evaluate(model, loader, device, amp):
    model.eval()
    totals = torch.zeros(2, device=device)
    samples = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
        totals[0] += nn.functional.cross_entropy(logits.float(), labels, reduction="sum")
        totals[1] += (logits.argmax(1) == labels).sum()
        samples += labels.numel()
    loss, accuracy = (totals / samples).tolist()
    return loss, accuracy
