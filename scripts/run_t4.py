"""Run the week-4 queue sequentially: E0 seeds 1-2, E1 at seed 0, then E3 seeds 0-2.

Each run resumes from last.pt, so rerunning this script after an interruption continues the queue.
E3 runs last because seeds 1 and 2 need the matching E0 ResNet-18 10% teacher.
"""
import argparse
import subprocess
import sys

E0 = [("configs/resnet18_e0.json", fraction) for fraction in ("0.1", "0.5", "1.0")]
E0 += [("configs/vit_e0.json", fraction) for fraction in ("0.1", "0.5", "1.0")]


def queue():
    for seed in ("1", "2"):
        for config, fraction in E0:
            yield ["src.train", "--config", config, "--fraction", fraction, "--seed", seed, "--resume"]
    for fraction in ("0.1", "1.0"):
        yield ["src.train", "--config", "configs/vit_e1.json", "--fraction", fraction, "--seed", "0", "--resume"]
    for seed in ("0", "1", "2"):
        yield ["src.distill", "--config", "configs/vit_deit_e3.json", "--seed", seed, "--resume"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = list(queue())
    for index, job in enumerate(jobs, 1):
        print(f"[{index}/{len(jobs)}] python -m {' '.join(job)}", flush=True)
        if not args.dry_run:
            subprocess.run([sys.executable, "-m", *job], check=True)


if __name__ == "__main__":
    main()
