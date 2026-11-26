import argparse
import json
from pathlib import Path

import torch
from filelock import FileLock
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from src.data import cifar_transform
from src.experiment import evaluate, save_json
from src.models import build_model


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
        model = build_model(config["model"], config["use_pos"]).to(device, memory_format=torch.channels_last)
        model.load_state_dict(best["model"])
        dataset = CIFAR10(data_dir, train=False, transform=cifar_transform())
        loader = DataLoader(dataset, batch_size=512, num_workers=workers, pin_memory=device.type == "cuda")
        amp = config["amp"] and device.type == "cuda"
        loss, accuracy = evaluate(model, loader, device, amp)
        result = {
            "run_id": metrics["run_id"], "best_epoch": metrics["best_epoch"],
            "samples": len(dataset), "loss": loss, "accuracy": accuracy, "device": str(device), "amp": amp,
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
