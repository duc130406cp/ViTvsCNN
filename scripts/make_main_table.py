import argparse
import csv
import json
import sys
from pathlib import Path


MODELS = ("vit", "resnet18")
FRACTIONS = (0.1, 0.5, 1.0)


def read_runs(directory, experiment, protocol, seed):
    for path in sorted(directory.glob("*/validation.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        config = run["config"]
        if (run["status"] == "completed" and run["seed"] == seed
                and config["experiment"] == experiment and config["protocol"] == protocol):
            yield run


def e0_rows(runs):
    by_cell = {}
    model_configs = {}
    common = set()
    for run in runs:
        config = run["config"]
        cell = config["model"], run["fraction"]
        if cell in by_cell:
            raise ValueError(f"Multiple completed runs for {cell}; specify a directory with one run per cell")
        if model_configs.setdefault(config["model"], config) != config or not config["use_pos"]:
            raise ValueError("E0 requires one baseline config per model across data fractions")
        common.add((run["split_id"], run["source_id"], config["epochs"], config["batch_size"],
                    config["warmup_fraction"], run["environment"]["amp"]))
        by_cell[cell] = run
    if len(common) > 1:
        raise ValueError("Runs differ in source, split, epochs, batch size, warmup or precision")
    for model in MODELS:
        for fraction in FRACTIONS:
            run = by_cell.get((model, fraction))
            values = (run["best_epoch"], run["best_val_accuracy"], run["best_val_loss"], run["run_id"]) if run else ("",) * 4
            yield model, fraction, "completed" if run else "missing", *values


def save_curves(runs, path):
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, len(FRACTIONS), figsize=(9, 3), sharey=True, layout="constrained")
    for axis, fraction in zip(axes, FRACTIONS):
        axis.set(title=f"{fraction:.0%}", xlabel="Epoch", ylim=(0, 100))
        for model, color in zip(MODELS, ("#17588c", "#9b4522")):
            run = next((item for item in runs if item["fraction"] == fraction and item["config"]["model"] == model), None)
            if run is None:
                continue
            history = run["history"]
            epochs = [entry["epoch"] for entry in history]
            axis.plot(epochs, [100 * entry["val_accuracy"] for entry in history], color=color, label=f"{model} val")
            axis.plot(epochs, [100 * entry["train_accuracy"] for entry in history], "--", color=color, label=f"{model} train")
    axes[0].set_ylabel("Accuracy (%)")
    axes[-1].legend(frameon=False, loc="lower right", fontsize=7)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Summarize completed validation runs as CSV")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--experiment", choices=("pilot", "E0"), default="E0")
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--curves", type=Path)
    args = parser.parse_args()
    if args.curves and args.experiment != "E0":
        parser.error("Curves require experiment E0")
    seed = args.seed if args.seed is not None else (2026 if args.experiment == "pilot" else 0)
    runs = read_runs(args.runs_dir, args.experiment, args.protocol, seed)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.experiment == "pilot":
        writer.writerow(("model", "fraction", "lr", "weight_decay", "epochs", "best_epoch", "val_accuracy",
                         "val_loss", "seconds_per_epoch", "run_id"))
        for run in runs:
            config = run["config"]
            writer.writerow((config["model"], run["fraction"], config["lr"], config["weight_decay"], config["epochs"],
                             run["best_epoch"], run["best_val_accuracy"], run["best_val_loss"],
                             run["elapsed_seconds"] / config["epochs"], run["run_id"]))
    else:
        runs = list(runs)
        rows = list(e0_rows(runs))
        if args.curves:
            if any(row[2] == "missing" for row in rows):
                parser.error("Curves require all six completed E0 runs")
            save_curves(runs, args.curves)
        writer.writerow(("model", "fraction", "status", "best_epoch", "val_accuracy", "val_loss", "run_id"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
