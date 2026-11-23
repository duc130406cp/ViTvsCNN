"""Tải CIFAR-10 về thư mục data/ ở gốc repo.

Chạy:  python scripts/download_data.py [--data_dir data]
"""
import argparse
import sys
from pathlib import Path

import torchvision


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định không in được tiếng Việt
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(root / "data"))
    args = ap.parse_args()

    train = torchvision.datasets.CIFAR10(args.data_dir, train=True, download=True)
    test = torchvision.datasets.CIFAR10(args.data_dir, train=False, download=True)
    assert len(train) == 50_000 and len(test) == 10_000
    print(f"CIFAR-10 sẵn sàng tại {args.data_dir}: train={len(train)}, test={len(test)}, lớp={train.classes}")


if __name__ == "__main__":
    main()
