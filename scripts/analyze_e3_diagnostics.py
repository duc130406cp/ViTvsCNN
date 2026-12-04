"""Forward-only E3 diagnostics on saved checkpoints:
1. E0 ViT vs Teacher ResNet-18 validation agreement (control baseline for E3's 52.97%).
2. Frozen best.pt Teacher ResNet-18 eval accuracy/error on augmented 10% training images.
"""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from scripts.make_t4_tables import load_runs
from src.data import FRACTIONS, cifar_transform, read_splits
from src.models import ResNet18, ViT


@torch.inference_mode()
def predict_all(model, loader, device):
    preds, labels = [], []
    for images, targets in loader:
        logits = model(images.to(device))
        preds.append(logits.argmax(dim=1).cpu())
        labels.append(targets)
    return torch.cat(preds), torch.cat(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--protocol", default="v1")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results/e3_diagnostics.csv"))
    args = parser.parse_args()

    device = torch.device(args.device)
    runs = load_runs(args.runs_dir, args.protocol)
    val_ds = CIFAR10(args.data_dir, train=True, transform=cifar_transform(train=False))
    train_aug_ds = CIFAR10(args.data_dir, train=True, transform=cifar_transform(train=True))
    splits = read_splits(args.data_dir / "splits.npz", val_ds.targets)

    val_loader = DataLoader(Subset(val_ds, splits["validation"]), batch_size=512, shuffle=False)
    train10_loader = DataLoader(Subset(train_aug_ds, splits[FRACTIONS[0.1]]), batch_size=256, shuffle=False)

    rows = []
    for seed in (0, 1, 2):
        r_run = runs[("E0", "resnet18", 0.1, seed)]
        v_run = runs[("E0", "vit", 0.1, seed)]
        r_ckpt = torch.load(args.runs_dir / r_run["run_id"] / "best.pt", map_location="cpu", weights_only=True)
        v_ckpt = torch.load(args.runs_dir / v_run["run_id"] / "best.pt", map_location="cpu", weights_only=True)

        teacher = ResNet18().to(device).eval()
        teacher.load_state_dict(r_ckpt["model"])
        vit_e0 = ViT(use_pos=True).to(device).eval()
        vit_e0.load_state_dict(v_ckpt["model"])

        t_val_preds, _ = predict_all(teacher, val_loader, device)
        v_val_preds, _ = predict_all(vit_e0, val_loader, device)
        e0_agree = float((t_val_preds == v_val_preds).float().mean().item() * 100.0)

        torch.manual_seed(1000 + seed)
        pass_accs = []
        for _ in range(args.passes):
            tp, ty = predict_all(teacher, train10_loader, device)
            pass_accs.append(float((tp == ty).float().mean().item() * 100.0))
        teacher_aug_acc = sum(pass_accs) / len(pass_accs)
        teacher_aug_err = 100.0 - teacher_aug_acc

        rows.append((
            seed,
            int(r_ckpt["validation"]["epoch"]),
            round(e0_agree, 2),
            round(teacher_aug_acc, 2),
            round(teacher_aug_err, 2),
            r_run["run_id"],
            v_run["run_id"],
        ))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow((
            "seed",
            "teacher_best_epoch",
            "e0_vit_vs_teacher_val_agreement",
            "teacher_best_eval_aug_train10_acc",
            "teacher_best_eval_aug_train10_err",
            "teacher_run_id",
            "vit_e0_run_id",
        ))
        writer.writerows(rows)
    print(args.out)


if __name__ == "__main__":
    main()
