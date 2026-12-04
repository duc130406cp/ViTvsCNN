"""Quantitative attention distance/self-mass (10% vs 100% vs E1) and Rollout-vs-GradCAM 4-group figures."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from scripts.make_t4_tables import load_runs
from src.attention import attention_rollout, mean_attention_distance
from src.data import cifar_transform, read_splits
from src.gradcam import GROUPS, GROUP_TITLES
from src.models import ViT


def uniform_attention_distance(grid=8):
    axis = torch.arange(grid, dtype=torch.float32)
    centers = torch.cartesian_prod(axis, axis)
    return float((torch.cdist(centers, centers) / (grid * math.sqrt(2))).mean().item())


def self_attention_mass(layers):
    result = []
    for layer in layers:
        weights = layer[:, :, 1:, 1:].float()
        patch_mass = weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        norm = weights / patch_mass
        result.append(norm.diagonal(dim1=-2, dim2=-1).mean(dim=-1))
    return torch.stack(result, dim=1)


def load_vit(run_dir, device):
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model = ViT(use_pos=ckpt["metadata"]["config"].get("use_pos", True))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.inference_mode()
def measure_attention_stats(model, dataset, indices, device, batch_size=64):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size)
    dists, self_masses = [], []
    for images, _ in loader:
        _, layers = model(images.to(device), return_attn=True)
        dists.append(mean_attention_distance(layers).cpu())
        self_masses.append(self_attention_mass(layers).cpu())
    return torch.cat(dists).mean(dim=0).numpy(), torch.cat(self_masses).mean(dim=0).numpy()


def plot_attention_distance(stats, uniform_dist, out_path):
    specs = [
        ("E0_100", "ViT E0 100%", "#17588c", "o"),
        ("E0_10", "ViT E0 10%", "#00897b", "s"),
        ("E1_100", "ViT E1 100% (no PE)", "#c0392b", "^"),
    ]
    blocks = np.arange(1, 7)
    comma_fmt = FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ","))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65), layout="constrained")

    ax = axes[0]
    for key, label, color, marker in specs:
        mat = stats[key]["distance"]
        for h in range(mat.shape[1]):
            ax.scatter(blocks + (h - 1.5) * 0.06, mat[:, h], color=color, marker=marker, s=18, alpha=0.55)
        ax.plot(blocks, mat.mean(axis=1), color=color, linewidth=1.7, marker=marker, markersize=4.5, label=label)
    uniform_str = f"{uniform_dist:.3f}".replace(".", ",")
    ax.axhline(uniform_dist, color="#555555", linestyle="--", linewidth=1.1, label=f"Mức tham chiếu ({uniform_str})")
    ax.set_title("Mean Attention Distance theo Block/Head", fontsize=9.2)
    ax.set_xlabel("Block", fontsize=8.8)
    ax.set_ylabel("Khoảng cách chuẩn hóa", fontsize=8.8)
    ax.set(xticks=blocks, ylim=(0.15, 0.45))
    ax.yaxis.set_major_formatter(comma_fmt)
    ax.tick_params(labelsize=8.2)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=7.6, loc="lower right")

    ax = axes[1]
    for key, label, color, marker in specs:
        mat = stats[key]["self_mass"]
        ax.plot(blocks, mat.mean(axis=1), color=color, linewidth=1.7, marker=marker, markersize=4.5, label=label)
        ax.fill_between(blocks, mat.min(axis=1), mat.max(axis=1), color=color, alpha=0.14)
    ax.axhline(1.0 / 64.0, color="#555555", linestyle="--", linewidth=1.1, label="Đồng đều (1/64)")
    ax.set_title("Self-Attention Mass theo Block\n(min–max 4 head)", fontsize=9.0)
    ax.set_xlabel("Block", fontsize=8.8)
    ax.set_ylabel("Trọng số tự chú ý", fontsize=8.8)
    ax.set(xticks=blocks)
    ax.yaxis.set_major_formatter(comma_fmt)
    ax.tick_params(labelsize=8.2)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(out_path)
    print(out_path.with_suffix(".png"))


@torch.inference_mode()
def plot_rollout_vs_gradcam(vit_model, samples_path, dataset, raw_dataset, device, out_path):
    payload = json.loads(samples_path.read_text(encoding="utf-8"))
    selected = payload["selected_samples"]
    fig, axes = plt.subplots(len(GROUPS), 6, figsize=(8.6, 5.75), layout="constrained")
    for row, group in enumerate(GROUPS):
        for col_idx, item in enumerate(selected[group][:2]):
            img, _ = raw_dataset[item["index"]]
            tensor_img, _ = dataset[item["index"]]
            _, layers = vit_model(tensor_img.unsqueeze(0).to(device), return_attn=True)
            rollout = attention_rollout(layers)[0].reshape(8, 8).cpu().numpy()
            rollout = (rollout - rollout.min()) / max(float(rollout.max() - rollout.min()), 1e-12)
            gradcam = np.asarray(item["gradcam_4x4"], dtype=np.float32)

            cnn_c = f"{item['cnn_conf']:.2f}".replace(".", ",")
            vit_c = f"{item['vit_conf']:.2f}".replace(".", ",")

            c0 = col_idx * 3
            axes[row, c0].imshow(img)
            axes[row, c0].set_title(f"{GROUP_TITLES[group]}\n{item['true_class']} (#{item['index']})", fontsize=8.3)

            bg1 = axes[row, c0 + 1].imshow(img)
            axes[row, c0 + 1].imshow(gradcam, alpha=0.58, cmap="jet", extent=bg1.get_extent(), interpolation="bilinear")
            axes[row, c0 + 1].set_title(f"Grad-CAM\nCNN: {item['cnn_class']} ({cnn_c})", fontsize=8.3)

            bg2 = axes[row, c0 + 2].imshow(img)
            axes[row, c0 + 2].imshow(rollout, alpha=0.62, cmap="magma", extent=bg2.get_extent(), interpolation="nearest")
            axes[row, c0 + 2].set_title(f"Rollout\nViT: {item['vit_class']} ({vit_c})", fontsize=8.3)

            for k in range(3):
                axes[row, c0 + k].set_axis_off()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(out_path)
    print(out_path.with_suffix(".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--protocol", default="v1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-csv", type=Path, default=Path("results/attention_summary_val.csv"))
    parser.add_argument("--out-dist", type=Path, default=Path("report/figures/attention_distance_val.pdf"))
    args = parser.parse_args()

    device = torch.device(args.device)
    runs = load_runs(args.runs_dir, args.protocol)
    dataset = CIFAR10(args.data_dir, train=True, transform=cifar_transform())
    raw_dataset = CIFAR10(args.data_dir, train=True)
    splits = read_splits(args.data_dir / "splits.npz", dataset.targets)
    val500 = splits["validation"].reshape(10, 500)[:, :50].ravel()

    targets = {
        "E0_100": runs[("E0", "vit", 1.0, args.seed)],
        "E0_10": runs[("E0", "vit", 0.1, args.seed)],
        "E1_100": runs[("E1", "vit", 1.0, args.seed)],
    }
    uniform_dist = uniform_attention_distance(8)
    stats, models = {}, {}
    for key, run in targets.items():
        model = load_vit(args.runs_dir / run["run_id"], device)
        dist, smass = measure_attention_stats(model, dataset, val500, device)
        stats[key] = {"distance": dist, "self_mass": smass, "run_id": run["run_id"]}
        models[key] = model

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("variant", "block", "head", "mean_attention_distance", "self_attention_mass",
                         "uniform_distance", "run_id"))
        for key, item in stats.items():
            for b in range(6):
                for h in range(4):
                    writer.writerow((
                        key, b + 1, h + 1,
                        round(float(item["distance"][b, h]), 6),
                        round(float(item["self_mass"][b, h]), 6),
                        round(uniform_dist, 6),
                        item["run_id"],
                    ))
    print(args.out_csv)

    plot_attention_distance(stats, uniform_dist, args.out_dist)

    samples_100 = Path("results/error_samples_val.json")
    if samples_100.exists():
        plot_rollout_vs_gradcam(models["E0_100"], samples_100, dataset, raw_dataset, device,
                                Path("report/figures/rollout_vs_gradcam_val.pdf"))
    samples_10 = Path("results/error_samples_val_10.json")
    if samples_10.exists():
        plot_rollout_vs_gradcam(models["E0_10"], samples_10, dataset, raw_dataset, device,
                                Path("report/figures/rollout_vs_gradcam_val_10.pdf"))


if __name__ == "__main__":
    main()
