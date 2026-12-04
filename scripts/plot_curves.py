"""Plot convergence curves for E0 (mean +- std over 3 seeds) and E2 (Mixup vs E0 baseline)."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from scripts.make_t4_tables import load_runs


COLORS = {"vit": "#17588c", "resnet18": "#9b4522"}
LABELS = {"vit": "ViT", "resnet18": "ResNet-18"}


def plot_e0_3seeds(runs, out_path, seeds=(0, 1, 2)):
    fractions = (0.1, 0.5, 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), sharey=True, layout="constrained")
    for ax, fraction in zip(axes, fractions):
        ax.set_title(f"{fraction:.0%} dữ liệu", fontsize=9.5)
        ax.set_xlabel("Epoch", fontsize=9.0)
        ax.set(ylim=(0, 100), xlim=(1, 20))
        ax.tick_params(labelsize=8.5)
        ax.grid(alpha=0.25, linestyle=":")
        for model in ("vit", "resnet18"):
            color = COLORS[model]
            label = LABELS[model]
            val_curves, train_curves = [], []
            for seed in seeds:
                history = runs[("E0", model, fraction, seed)]["history"]
                val_curves.append([100.0 * e["val_accuracy"] for e in history])
                train_curves.append([100.0 * e["train_accuracy"] for e in history])
            val_arr = np.asarray(val_curves)
            train_arr = np.asarray(train_curves)
            epochs = np.arange(1, val_arr.shape[1] + 1)
            val_mean, val_std = val_arr.mean(axis=0), val_arr.std(axis=0, ddof=1)
            train_mean = train_arr.mean(axis=0)
            ax.plot(epochs, val_mean, color=color, linewidth=1.7, label=f"{label} val")
            ax.fill_between(epochs, val_mean - val_std, val_mean + val_std, color=color, alpha=0.18)
            ax.plot(epochs, train_mean, "--", color=color, linewidth=1.1, alpha=0.75, label=f"{label} train")
    axes[0].set_ylabel("Accuracy (%)", fontsize=9.0)
    axes[-1].legend(frameon=False, loc="lower right", fontsize=7.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(out_path)
    print(out_path.with_suffix(".png"))


def plot_e2_vs_e0(runs, out_path, seed=0):
    fractions = (0.1, 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.25), sharey=True, layout="constrained")
    for ax, fraction in zip(axes, fractions):
        ax.set_title(f"{fraction:.0%} dữ liệu (seed {seed})", fontsize=9.2)
        ax.set_xlabel("Epoch", fontsize=8.8)
        ax.set(ylim=(0, 100), xlim=(1, 20))
        ax.tick_params(labelsize=8.2)
        ax.grid(alpha=0.25, linestyle=":")
        for model in ("vit", "resnet18"):
            color = COLORS[model]
            label = LABELS[model]
            h_e0 = runs[("E0", model, fraction, seed)]["history"]
            h_e2 = runs[("E2", model, fraction, seed)]["history"]
            epochs = [e["epoch"] for e in h_e0]
            ax.plot(epochs, [100.0 * e["val_accuracy"] for e in h_e0], color=color, linewidth=1.5,
                    label=f"{label} E0")
            ax.plot(epochs, [100.0 * e["val_accuracy"] for e in h_e2], "--", color=color, linewidth=1.5,
                    label=f"{label} E2 Mixup")
    axes[0].set_ylabel("Val Accuracy (%)", fontsize=8.8)
    axes[-1].legend(frameon=False, loc="lower right", fontsize=7.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(out_path)
    print(out_path.with_suffix(".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--protocol", default="v1")
    parser.add_argument("--e0-out", type=Path, default=Path("report/figures/e0_curves_3seeds.pdf"))
    parser.add_argument("--e2-out", type=Path, default=Path("report/figures/e2_vs_e0_curves.pdf"))
    args = parser.parse_args()
    runs = load_runs(args.runs_dir, args.protocol)
    plot_e0_3seeds(runs, args.e0_out)
    if ("E2", "vit", 0.1, 0) in runs:
        plot_e2_vs_e0(runs, args.e2_out)


if __name__ == "__main__":
    main()
