import argparse
import json
import platform
from pathlib import Path

import torch
from filelock import FileLock
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from src.data import cifar_transform
from src.deit import DistilledViT
from src.experiment import evaluate, save_json
from src.models import build_model


@torch.inference_mode()
def evaluate_distilled(model, loader, device, amp):
    model.eval()
    totals = torch.zeros(4, device=device)
    samples = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            cls_logits, dist_logits = model(images)
        probabilities = (cls_logits.float().softmax(-1) + dist_logits.float().softmax(-1)) / 2
        totals[0] += nn.functional.nll_loss(probabilities.clamp_min(1e-12).log(), labels, reduction="sum")
        totals[1] += (probabilities.argmax(1) == labels).sum()
        totals[2] += (cls_logits.argmax(1) == labels).sum()
        totals[3] += (dist_logits.argmax(1) == labels).sum()
        samples += labels.numel()
    loss, accuracy, cls_accuracy, dist_accuracy = (totals / samples).tolist()
    return loss, accuracy, cls_accuracy, dist_accuracy


def test_run(run_dir, data_dir, device, workers):
    test_path = run_dir / "test.json"
    with FileLock(run_dir / ".lock", timeout=0):
        if test_path.exists():
            return json.loads(test_path.read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "validation.json").read_text(encoding="utf-8"))
        config = metrics["config"]
        if metrics["status"] != "completed" or config["experiment"] == "pilot":
            raise ValueError("Test evaluation requires a completed confirmation run")
        best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        if best["metadata"]["run_id"] != metrics["run_id"] or best["validation"]["epoch"] != metrics["best_epoch"]:
            raise ValueError("Best checkpoint does not match the validation record")
        is_deit = config["model"] == "vit_deit"
        model = (DistilledViT() if is_deit else build_model(config["model"], config.get("use_pos", True))).to(
            device, memory_format=torch.channels_last,
        )
        model.load_state_dict(best["model"])
        dataset = CIFAR10(data_dir, train=False, transform=cifar_transform())
        loader = DataLoader(dataset, batch_size=512, num_workers=workers, pin_memory=device.type == "cuda")
        amp = config["amp"] and device.type == "cuda"
        extra = {}
        if is_deit:
            loss, accuracy, cls_accuracy, dist_accuracy = evaluate_distilled(model, loader, device, amp)
            extra = {"cls_accuracy": cls_accuracy, "dist_accuracy": dist_accuracy}
        else:
            loss, accuracy = evaluate(model, loader, device, amp)
        result = {
            "run_id": metrics["run_id"], "best_epoch": metrics["best_epoch"],
            "samples": len(dataset), "loss": loss, "accuracy": accuracy, "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
            "amp": amp, **extra,
        }
        save_json(test_path, result)
        return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate a completed run on the CIFAR-10 test split")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    result = test_run(args.run_dir, args.data_dir, torch.device(args.device), args.workers)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
