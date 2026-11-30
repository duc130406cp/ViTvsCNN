"""Run the E2 Mixup ablation queue sequentially: ViT and ResNet-18 at 10% and 100%, seed 0."""
import argparse
import subprocess
import sys

JOBS = [
    ("configs/vit_e2.json", "0.1"),
    ("configs/vit_e2.json", "1.0"),
    ("configs/resnet18_e2.json", "0.1"),
    ("configs/resnet18_e2.json", "1.0"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for index, (config, fraction) in enumerate(JOBS, 1):
        cmd = ["src.mixup", "--config", config, "--fraction", fraction, "--seed", str(args.seed), "--resume"]
        print(f"[{index}/{len(JOBS)}] python -m {' '.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run([sys.executable, "-m", *cmd], check=True)


if __name__ == "__main__":
    main()
