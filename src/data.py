import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


FRACTIONS = {0.1: "train_010", 0.5: "train_050", 1.0: "train_100"}
VAL_SEED = 42
SUBSET_SEED = 123


def make_splits(targets):
    targets = np.asarray(targets)
    if not np.array_equal(np.bincount(targets), np.full(10, 5000)):
        raise ValueError("Expected 5,000 training images per CIFAR-10 class")
    val_rng = np.random.RandomState(VAL_SEED)
    subset_rng = np.random.RandomState(SUBSET_SEED)
    classes = [val_rng.permutation(np.flatnonzero(targets == label)) for label in range(10)]
    pool = [subset_rng.permutation(indices[500:]) for indices in classes]
    splits = {"validation": np.concatenate([indices[:500] for indices in classes])}
    for fraction, name in FRACTIONS.items():
        splits[name] = np.concatenate([indices[: int(len(indices) * fraction)] for indices in pool])
    return splits


def split_id(splits):
    digest = hashlib.sha256()
    for name in ("validation", *FRACTIONS.values()):
        digest.update(splits[name].astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def read_splits(path, targets):
    expected = make_splits(targets)
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(expected):
            raise ValueError(f"Invalid split manifest: {path}")
        splits = {name: archive[name] for name in expected}
    if any(splits[name].dtype.kind not in "iu" or not np.array_equal(splits[name], indices)
           for name, indices in expected.items()):
        raise ValueError(f"Split manifest differs from the fixed CIFAR-10 protocol: {path}")
    return splits


def write_splits(path, targets):
    if path.exists():
        return read_splits(path, targets)
    splits = make_splits(targets)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            np.savez_compressed(temp, **splits)
            temp.close()
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return splits


def cifar_transform(train=False):
    augmentation = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if train else []
    return transforms.Compose([*augmentation, transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])


def train_loaders(data_dir, manifest, fraction, batch_size, workers, pin_memory):
    train = datasets.CIFAR10(data_dir, train=True, transform=cifar_transform(train=True))
    validation = datasets.CIFAR10(data_dir, train=True, transform=cifar_transform())
    splits = read_splits(manifest, train.targets)
    train_generator = torch.Generator()
    train_loader = DataLoader(
        Subset(train, splits[FRACTIONS[fraction]]), batch_size=batch_size, shuffle=True,
        generator=train_generator, num_workers=workers, drop_last=True, pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        Subset(validation, splits["validation"]), batch_size=512, num_workers=workers, pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(VAL_SEED),
    )
    return train_loader, val_loader, split_id(splits)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare the shared CIFAR-10 split manifest")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    dataset = datasets.CIFAR10(args.data_dir, train=True, download=args.download)
    path = args.manifest or args.data_dir / "splits.npz"
    splits = write_splits(path, dataset.targets)
    print(f"{path} {split_id(splits)} { {name: len(indices) for name, indices in splits.items()} }")


if __name__ == "__main__":
    main()
