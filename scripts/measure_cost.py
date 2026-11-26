import argparse
import csv
import json
import tempfile
import time
from pathlib import Path

import torch

from scripts.make_main_table import read_runs
from src.experiment import save_checkpoint


def measure(runs_dir, repeats):
    for run in read_runs(runs_dir, "E0", "v1", 0):
        directory = runs_dir / run["run_id"]
        best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        last = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
        if torch.cuda.is_available():
            last["model"] = {name: value.cuda() for name, value in last["model"].items()}
            for state in last["optimizer"]["state"].values():
                for name, value in state.items():
                    if isinstance(value, torch.Tensor):
                        state[name] = value.cuda()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory(dir=runs_dir) as temporary:
            output = Path(temporary)
            started = time.perf_counter()
            for _ in range(repeats):
                save_checkpoint(output / "last.pt", last)
                save_checkpoint(output / "best.pt", best)
            checkpoint_seconds = (time.perf_counter() - started) / repeats
        train_val_seconds = run["elapsed_seconds"] / len(run["history"])
        yield {
            "model": run["config"]["model"], "fraction": run["fraction"],
            "train_val_seconds_per_epoch": train_val_seconds,
            "checkpoint_pair_seconds": checkpoint_seconds,
            "estimated_seconds_per_epoch": train_val_seconds + checkpoint_seconds,
            "checkpoint_repeats": repeats, "run_id": run["run_id"],
        }


def measure_distillation(runs_dir):
    from src.data import train_loaders
    from src.deit import DistilledViT, HardDistillationLoss
    from src.experiment import seed_everything
    from src.models import ResNet18

    seed_everything(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_run = next(run for run in read_runs(runs_dir, "E0", "v1", 0)
                       if run["config"]["model"] == "resnet18" and run["fraction"] == 0.1)
    saved = torch.load(runs_dir / teacher_run["run_id"] / "best.pt", map_location="cpu", weights_only=True)
    teacher = ResNet18().to(device, memory_format=torch.channels_last)
    teacher.load_state_dict(saved["model"])
    student = DistilledViT().to(device, memory_format=torch.channels_last)
    criterion = HardDistillationLoss(teacher)
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.001, fused=device.type == "cuda")
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    train, validation, _ = train_loaders(Path("data"), Path("data/splits.npz"), 0.1, 128, 0, amp)
    if amp:
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for images, labels in train:
        images = images.to(device, memory_format=torch.channels_last)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            outputs = student(images)
            loss, _, _ = criterion(outputs, images, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    student.eval()
    with torch.inference_mode():
        for images, _ in validation:
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                student.predict_proba(images.to(device, memory_format=torch.channels_last))
    if amp:
        torch.cuda.synchronize(device)
    train_val = time.perf_counter() - started
    checkpoint = {"model": student.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}
    with tempfile.TemporaryDirectory(dir=runs_dir) as temporary:
        started = time.perf_counter()
        save_checkpoint(Path(temporary) / "last.pt", checkpoint)
        save_checkpoint(Path(temporary) / "best.pt", {"model": student.state_dict()})
        checkpoint_seconds = time.perf_counter() - started
    return {
        "model": "vit_deit", "fraction": 0.1, "train_val_seconds_per_epoch": train_val,
        "checkpoint_pair_seconds": checkpoint_seconds, "estimated_seconds_per_epoch": train_val + checkpoint_seconds,
        "checkpoint_repeats": 1, "run_id": "timing_only_teacher_" + teacher_run["run_id"],
    }


def main():
    parser = argparse.ArgumentParser(description="Measure serialization overhead using saved E0 checkpoints")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results/cost.csv"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--distillation", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected at least one repeat")
    rows = list(measure(args.runs_dir, args.repeats))
    if len(rows) != 6:
        raise ValueError("Expected six completed E0 runs")
    if args.distillation:
        rows.append(measure_distillation(args.runs_dir))
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    hours = sum(row["estimated_seconds_per_epoch"] * 20 for row in rows if row["model"] != "vit_deit") / 3600
    if args.distillation:
        costs = {(row["model"], row["fraction"]): row["estimated_seconds_per_epoch"] * 20 / 3600 for row in rows}
        vit_extremes = costs["vit", 0.1] + costs["vit", 1.0]
        cnn_extremes = costs["resnet18", 0.1] + costs["resnet18", 1.0]
        estimates = [
            {"experiment": "E0_seed1_seed2", "remaining_runs": 12, "estimated_gpu_hours": hours * 2, "planning_multiplier": 1},
            {"experiment": "E1_no_position", "remaining_runs": 2, "estimated_gpu_hours": vit_extremes, "planning_multiplier": 1},
            {"experiment": "E2_mixup", "remaining_runs": 4, "estimated_gpu_hours": (vit_extremes + cnn_extremes) * 2, "planning_multiplier": 2},
            {"experiment": "E3_distillation", "remaining_runs": 3, "estimated_gpu_hours": costs["vit_deit", 0.1] * 3, "planning_multiplier": 1},
        ]
        with args.output.with_name("budget.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=estimates[0])
            writer.writeheader()
            writer.writerows(estimates)
    print(json.dumps({"one_e0_seed_hours": hours, "remaining_e0_two_seeds_hours": hours * 2}, indent=2))


if __name__ == "__main__":
    main()
