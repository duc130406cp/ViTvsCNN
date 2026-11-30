"""E2: Mixup ablation (alpha=0.2) for ViT and ResNet-18 under protocol v1.

The baseline training files (data, experiment, models, train) are left untouched so E0/E1 keep the
recorded source_id; this module reuses their data split, schedule, checkpointing and RNG handling.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from src.data import FRACTIONS, train_loaders
from src.experiment import (
    capture_rng, evaluate, learning_rate, make_optimizer, restore_rng, run_id,
    save_checkpoint, save_json, seed_everything, source_commit, source_id,
)
from src.models import build_model


@dataclass(frozen=True)
class MixupConfig:
    experiment: str
    protocol: str
    model: str
    epochs: int
    lr: float
    weight_decay: float
    mixup_alpha: float = 0.2
    mixup_prob: float = 1.0
    batch_size: int = 128
    warmup_fraction: float = 0.05
    amp: bool = True
    use_pos: bool = True

    def __post_init__(self):
        if self.experiment != "E2":
            raise ValueError("Experiment must be E2")
        if self.model not in {"vit", "resnet18"}:
            raise ValueError("Model must be vit or resnet18")
        if not self.use_pos:
            raise ValueError("E2 Mixup keeps positional embeddings enabled")
        if self.epochs < 1 or not 1 <= self.batch_size <= 4500 or not 0 <= self.warmup_fraction < 1:
            raise ValueError("Expected positive epochs, batch size in [1, 4500] and warmup in [0, 1)")
        if not math.isfinite(self.lr) or self.lr <= 0 or not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Expected a positive learning rate and nonnegative weight decay")
        if not math.isfinite(self.mixup_alpha) or self.mixup_alpha <= 0:
            raise ValueError("Expected a positive mixup_alpha")
        if not math.isfinite(self.mixup_prob) or not 0.0 < self.mixup_prob <= 1.0:
            raise ValueError("Expected mixup_prob in (0, 1]")


def mixup_source_id():
    digest = hashlib.sha256(source_id().encode())
    digest.update(Path(__file__).read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def mixup_batch(images, labels, alpha, prob=1.0):
    if prob < 1.0 and np.random.random() >= prob:
        return images, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1.0 - lam) * images[perm]
    return mixed, labels, labels[perm], lam


def mixup_loss(logits, labels_a, labels_b, lam):
    logits_f = logits.float()
    return lam * nn.functional.cross_entropy(logits_f, labels_a) + (1.0 - lam) * nn.functional.cross_entropy(logits_f, labels_b)


def train_epoch(model, loader, optimizer, scaler, config, device, step, total_steps):
    model.train()
    totals = torch.zeros(2, device=device)
    samples = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        mixed, labels_a, labels_b, lam = mixup_batch(images, labels, config.mixup_alpha, config.mixup_prob)
        lr = learning_rate(step, total_steps, config.lr, config.warmup_fraction)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = model(mixed)
        loss = mixup_loss(logits, labels_a, labels_b, lam)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        count = labels.numel()
        preds = logits.detach().argmax(1)
        soft_correct = lam * (preds == labels_a).float() + (1.0 - lam) * (preds == labels_b).float()
        totals[0] += loss.detach() * count
        totals[1] += soft_correct.sum()
        samples += count
        step += 1
    train_loss, train_accuracy = (totals / samples).tolist()
    return train_loss, train_accuracy, step


def validation_result(metadata, history, best):
    return {
        **metadata,
        "status": "completed" if len(history) == metadata["config"]["epochs"] else "running",
        "best_epoch": best["epoch"],
        "best_val_accuracy": best["val_accuracy"],
        "best_val_loss": best["val_loss"],
        "elapsed_seconds": sum(epoch["seconds"] for epoch in history),
        "history": history,
    }


def train_run(config, fraction, seed, data_dir, manifest, out_dir, device, workers, resume=False):
    seed_everything(seed)
    amp = config.amp and device.type == "cuda"
    train_loader, val_loader, split = train_loaders(
        data_dir, manifest, fraction, config.batch_size, workers, device.type == "cuda",
    )
    metadata = {
        "config": asdict(config), "fraction": fraction, "seed": seed, "split_id": split,
        "commit": source_commit(), "source_id": mixup_source_id(), "baseline_source_id": source_id(),
        "steps_per_epoch": len(train_loader), "workers": workers,
        "environment": {
            "device": str(device), "amp": amp, "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        },
    }
    run_name = run_id(metadata["config"], fraction, seed, split, metadata["source_id"], metadata["environment"], workers)
    metadata["run_id"] = run_name
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(run_dir / ".lock", timeout=0):
        fit(config, seed, device, train_loader, val_loader, metadata, run_dir, resume)
    return run_dir


def fit(config, seed, device, train_loader, val_loader, metadata, run_dir, resume):
    model = build_model(config.model, config.use_pos).to(device, memory_format=torch.channels_last)
    metadata["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    optimizer = make_optimizer(model, config)
    amp = metadata["environment"]["amp"]
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    total_steps = config.epochs * len(train_loader)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    metrics_path = run_dir / "validation.json"
    history, best, best_weights, step = [], None, None, 0
    if last_path.exists():
        if not resume:
            raise FileExistsError(f"Run already exists: {run_dir}. Use --resume to continue it.")
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if {**metadata, "commit": saved["metadata"]["commit"]} != saved["metadata"]:
            raise ValueError("Checkpoint metadata differs from the current run")
        metadata["commit"] = saved["metadata"]["commit"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        history, best, best_weights, step = (saved[key] for key in ("history", "best", "best_weights", "step"))
        restore_rng(saved["rng"], device)
        save_checkpoint(best_path, {"metadata": metadata, "model": best_weights, "validation": best})
        save_json(metrics_path, validation_result(metadata, history, best))
        del saved
    if len(history) == config.epochs:
        return

    print(run_dir, flush=True)
    with SummaryWriter(run_dir / "tensorboard", purge_step=len(history) + 1) as writer:
        for epoch in range(len(history) + 1, config.epochs + 1):
            started = time.perf_counter()
            train_loader.generator.manual_seed(seed + epoch - 1)
            train_loss, train_acc, step = train_epoch(
                model, train_loader, optimizer, scaler, config, device, step, total_steps,
            )
            val_loss, val_acc = evaluate(model, val_loader, device, amp)
            if not all(map(math.isfinite, (train_loss, train_acc, val_loss, val_acc))):
                raise FloatingPointError(f"Nonfinite metrics at epoch {epoch}")
            entry = {
                "epoch": epoch, "step": step, "train_loss": train_loss, "train_accuracy": train_acc,
                "val_loss": val_loss, "val_accuracy": val_acc, "seconds": time.perf_counter() - started,
            }
            history.append(entry)
            improved = best is None or (val_acc, -val_loss) > (best["val_accuracy"], -best["val_loss"])
            if improved:
                best = entry
                best_weights = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}
            save_checkpoint(last_path, {
                "metadata": metadata, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "rng": capture_rng(device), "history": history,
                "best": best, "best_weights": best_weights, "step": step,
            })
            if improved:
                save_checkpoint(best_path, {"metadata": metadata, "model": best_weights, "validation": best})
            save_json(metrics_path, validation_result(metadata, history, best))
            for metric in ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"):
                writer.add_scalar(metric, entry[metric], epoch)
            writer.flush()
            print(f"{epoch:3d}/{config.epochs} train {train_acc:.4f} val {val_acc:.4f} "
                  f"val_loss {val_loss:.4f} {entry['seconds']:.1f}s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train an E2 Mixup run and save validation metrics")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fraction", type=float, choices=(0.1, 1.0), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    config = MixupConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    if not 0 <= args.seed < 2**32 or args.workers < 0:
        parser.error("Expected seed in [0, 2**32) and a nonnegative worker count")
    run_dir = train_run(config, args.fraction, args.seed, args.data_dir, args.manifest or args.data_dir / "splits.npz",
                        args.out_dir, torch.device(args.device), args.workers, args.resume)
    print(run_dir / "validation.json")


if __name__ == "__main__":
    main()
