import argparse
import csv
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.artifacts import verify
from src.train import main as train_main, train_epoch


def smoke_resume(device):
    for model in ("vit", "resnet18"):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            common = ["--config", f"configs/{model}_pilot.json", "--epochs", "2", "--fraction", "0.1",
                      "--seed", "2026", "--workers", "0", "--device", device]
            train_main([*common, "--out-dir", str(root / "full")])

            def interrupt(*args):
                if args[-2]:
                    raise InterruptedError("Simulated interruption at an epoch boundary")
                return train_epoch(*args)

            with patch("src.train.train_epoch", side_effect=interrupt):
                try:
                    train_main([*common, "--out-dir", str(root / "resumed")])
                except InterruptedError:
                    pass
                else:
                    raise AssertionError("Expected the short run to be interrupted")
            train_main([*common, "--out-dir", str(root / "resumed"), "--resume"])
            full = torch.load(next((root / "full").glob("*/last.pt")), map_location="cpu", weights_only=True)
            resumed = torch.load(next((root / "resumed").glob("*/last.pt")), map_location="cpu", weights_only=True)
            torch.testing.assert_close(full["model"], resumed["model"], rtol=1e-5, atol=1e-6)
            if full["step"] != resumed["step"]:
                raise AssertionError("Resume changed the number of updates")
            print(f"{model}: interrupted and uninterrupted two-epoch runs match")


def compare_table(command, expected):
    text = subprocess.check_output([sys.executable, "-m", "scripts.make_main_table", *command], text=True)
    actual_rows = list(csv.DictReader(io.StringIO(text)))
    with expected.open(newline="", encoding="utf-8") as stream:
        if actual_rows != list(csv.DictReader(stream)):
            raise AssertionError(f"Reproduced table differs: {expected}")
    print(f"Reproduced {expected}")


def main():
    parser = argparse.ArgumentParser(description="Reproduce T1-T3 tables, validation and analysis")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    subprocess.run([sys.executable, "-m", "src.data"], check=True)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], check=True)
    verify(args.device)
    compare_table(["--experiment", "pilot", "--protocol", "pilot-v1"], Path("results/pilot_validation.csv"))
    compare_table(["--protocol", "v1", "--seed", "0", "--curves", "runs/seed0_curves_reproduced.pdf"],
                  Path("results/seed0_validation.csv"))
    analysis = json.loads(Path("runs/seed0_attention.json").read_text(encoding="utf-8"))
    subprocess.run([
        sys.executable, "-m", "src.attention", "--device", args.device,
        "--run-dir", str(Path("runs") / analysis["run_id"]),
        "--output", "runs/seed0_attention_reproduced.json", "--figure", "runs/seed0_attention_reproduced.pdf",
    ], check=True)
    reproduced = json.loads(Path("runs/seed0_attention_reproduced.json").read_text(encoding="utf-8"))
    if reproduced["validation_indices"] != analysis["validation_indices"]:
        raise AssertionError("Attention analysis selected different validation images")
    torch.testing.assert_close(torch.tensor(reproduced["mean_attention_distance"]),
                               torch.tensor(analysis["mean_attention_distance"]), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(torch.tensor(reproduced["sample"]["rollout"]),
                               torch.tensor(analysis["sample"]["rollout"]), rtol=1e-4, atol=1e-6)
    if args.smoke_resume:
        smoke_resume(args.device)
    print("T1-T3 reproduction passed")


if __name__ == "__main__":
    main()
