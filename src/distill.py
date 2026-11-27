"""E3: DeiT-style hard distillation of the ViT student from the frozen E0 ResNet-18 teacher.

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

import torch
from filelock import FileLock
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from src.data import train_loaders
from src.deit import DistilledViT, HardDistillationLoss
from src.experiment import (
    capture_rng, learning_rate, restore_rng, run_id, save_checkpoint, save_json, seed_everything,
    source_commit, source_id,
)
from src.models import ResNet18

NO_DECAY = {"cls", "pos", "dist_token", "dist_pos"}


@dataclass(frozen=True)
class DistillConfig:
    experiment: str
    protocol: str
    model: str
    epochs: int
    lr: float
    weight_decay: float
    teacher_model: str
    teacher_experiment: str
    teacher_fraction: float
    batch_size: int = 128
    warmup_fraction: float = 0.05
    amp: bool = True

    def __post_init__(self):
        if (self.experiment, self.model, self.teacher_model) != ("E3", "vit_deit", "resnet18"):
            raise ValueError("E3 distils vit_deit from a resnet18 teacher")
        if self.teacher_experiment != "E0" or self.teacher_fraction != 0.1:
            raise ValueError("The E3 teacher is the E0 ResNet-18 trained on 10%")
        if self.epochs < 1 or not 1 <= self.batch_size <= 4500 or not 0 <= self.warmup_fraction < 1:
            raise ValueError("Expected positive epochs, batch size in [1, 4500] and warmup in [0, 1)")
        if not math.isfinite(self.lr) or self.lr <= 0 or not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Expected a positive learning rate and nonnegative weight decay")


def distill_source_id():
    digest = hashlib.sha256(source_id().encode())
    for name in ("deit.py", "distill.py"):
        digest.update(Path(__file__).with_name(name).read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def find_teacher(runs_dir, config, seed):
    matches = []
    for path in sorted(runs_dir.glob("*/validation.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if (run["status"] == "completed" and run["seed"] == seed and run["fraction"] == config.teacher_fraction
                and run["config"]["experiment"] == config.teacher_experiment
                and run["config"]["protocol"] == config.protocol
                and run["config"]["model"] == config.teacher_model and run["source_id"] == source_id()):
            matches.append(run)
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one completed {config.teacher_model} {config.teacher_experiment} "
                                f"teacher at {config.teacher_fraction:.0%} seed {seed}, found {len(matches)}")
    return matches[0]


def load_teacher(runs_dir, run, device):
    saved = torch.load(runs_dir / run["run_id"] / "best.pt", map_location="cpu", weights_only=True)
    if saved["metadata"]["run_id"] != run["run_id"] or saved["validation"]["epoch"] != run["best_epoch"]:
        raise ValueError("Teacher best checkpoint does not match its validation record")
    teacher = ResNet18().to(device, memory_format=torch.channels_last)
    teacher.load_state_dict(saved["model"])
    return teacher


def make_optimizer(model, config):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if parameter.ndim < 2 or name in NO_DECAY else decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config.lr, weight_decay=config.weight_decay, fused=next(model.parameters()).is_cuda,
    )


def train_epoch(model, criterion, loader, optimizer, scaler, config, device, step, total_steps):
    model.train()
    totals = torch.zeros(4, device=device)
    samples = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        lr =learning_rate(step, total_steps, config.lr, config.warmup_fraction)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            outputs = model(images)
            loss, cls_loss, dist_loss = criterion(outputs, images, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        count = labels.numel()
        probabilities = (outputs[0].detach().float().softmax(-1) + outputs[1].detach().float().softmax(-1)) / 2
        totals[0] += loss.detach() * count
        totals[1] += cls_loss.detach() * count
        totals[2] += dist_loss.detach() * count
        totals[3] += (probabilities.argmax(1) == labels).sum()
        samples += count
        step += 1
    loss, cls_loss, dist_loss, accuracy = (totals / samples).tolist()
    return {"train_loss": loss, "train_cls_loss": cls_loss, "train_dist_loss": dist_loss,
            "train_accuracy": accuracy}, step


@torch.inference_mode()
def evaluate(model, teacher, loader, device, amp):
    """Accuracy and NLL of the averaged cls/dist prediction, plus each head and teacher agreement."""
    model.eval()
    totals = torch.zeros(5, device=device)
    samples = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            cls_logits, dist_logits = model(images)
            teacher_labels = teacher(images).argmax(1)
        probabilities = (cls_logits.float().softmax(-1) + dist_logits.float().softmax(-1)) / 2
        prediction = probabilities.argmax(1)
        totals[0] += nn.functional.nll_loss(probabilities.clamp_min(1e-12).log(), labels, reduction="sum")
        totals[1] += (prediction == labels).sum()
        totals[2] += (cls_logits.argmax(1) == labels).sum()
        totals[3] += (dist_logits.argmax(1) == labels).sum()
        totals[4] += (prediction == teacher_labels).sum()
        samples += labels.numel()
    loss, accuracy, cls_accuracy, dist_accuracy, agreement = (totals / samples).tolist()
    return {"val_loss": loss, "val_accuracy": accuracy, "val_cls_accuracy": cls_accuracy,
            "val_dist_accuracy": dist_accuracy, "val_teacher_agreement": agreement}


def train_run(config, seed, data_dir, manifest, runs_dir, out_dir, device, workers, resume=False):
    teacher_run = find_teacher(runs_dir, config, seed)
    seed_everything(seed)
    amp = config.amp and device.type == "cuda"
    train_loader, val_loader, split = train_loaders(
        data_dir, manifest, config.teacher_fraction, config.batch_size, workers, device.type == "cuda",
    )
    if split != teacher_run["split_id"]:
        raise ValueError("Teacher was trained on a different split manifest")
    metadata = {
        "config": asdict(config), "fraction": config.teacher_fraction, "seed": seed, "split_id": split,
        "commit": source_commit(), "source_id": distill_source_id(), "baseline_source_id": source_id(),
        "steps_per_epoch": len(train_loader), "workers": workers,
        "teacher": {"run_id": teacher_run["run_id"], "best_epoch": teacher_run["best_epoch"],
                    "best_val_accuracy": teacher_run["best_val_accuracy"]},
        "environment": {
            "device": str(device), "amp": amp, "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        },
    }
    name = run_id(metadata["config"], config.teacher_fraction, seed, split, metadata["source_id"],
                  metadata["environment"], workers)
    metadata["run_id"] = name
    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    teacher = load_teacher(runs_dir, teacher_run, device)
    with FileLock(run_dir / ".lock", timeout=0):
        fit(config, seed, device, teacher, train_loader, val_loader, metadata, run_dir, resume)
    return run_dir


def validation_result(metadata, history, best):
    return {
        **metadata,
        "status": "completed" if len(history) == metadata["config"]["epochs"] else "running",
        "best_epoch": best["epoch"], "best_val_accuracy": best["val_accuracy"], "best_val_loss": best["val_loss"],
        "elapsed_seconds": sum(epoch["seconds"] for epoch in history), "history": history,
    }


def fit(config, seed, device, teacher, train_loader, val_loader, metadata, run_dir, resume):
    model = DistilledViT().to(device, memory_format=torch.channels_last)
    criterion = HardDistillationLoss(teacher)
    metadata["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    optimizer = make_optimizer(model, config)
    amp = metadata["environment"]["amp"]
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    total_steps = config.epochs * len(train_loader)
    last_path, best_path, metrics_path = run_dir / "last.pt", run_dir / "best.pt", run_dir / "validation.json"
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
            train_metrics, step = train_epoch(
                model, criterion, train_loader, optimizer, scaler, config, device, step, total_steps,
            )
            val_metrics = evaluate(model, teacher, val_loader, device, amp)
            entry = {"epoch": epoch, "step": step, **train_metrics, **val_metrics,
                     "seconds": time.perf_counter() - started}
            if not all(math.isfinite(value) for value in entry.values()):
                raise FloatingPointError(f"Nonfinite metrics at epoch {epoch}")
            history.append(entry)
            improved = best is None or (entry["val_accuracy"], -entry["val_loss"]) > (best["val_accuracy"], -best["val_loss"])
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
            for metric, value in entry.items():
                if metric not in ("epoch", "step"):
                    writer.add_scalar(metric, value, epoch)
            writer.flush()
            print(f"{epoch:3d}/{config.epochs} train {entry['train_accuracy']:.4f} val {entry['val_accuracy']:.4f} "
                  f"(cls {entry['val_cls_accuracy']:.4f} dist {entry['val_dist_accuracy']:.4f}) "
                  f"val_loss {entry['val_loss']:.4f} {entry['seconds']:.1f}s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the E3 distilled ViT from its matching-seed teacher")
    parser.add_argument("--config", type=Path, default=Path("configs/vit_deit_e3.json"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Where the E0 teacher runs live")
    parser.add_argument("--out-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    config = DistillConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    if not 0 <= args.seed < 2**32 or args.workers < 0:
        parser.error("Expected seed in [0, 2**32) and a nonnegative worker count")
    run_dir = train_run(config, args.seed, args.data_dir, args.manifest or args.data_dir / "splits.npz",
                        args.runs_dir, args.out_dir, torch.device(args.device), args.workers, args.resume)
    print(run_dir / "validation.json")


if __name__ == "__main__":
    main()
