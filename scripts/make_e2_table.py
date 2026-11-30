"""Summarize E2 (Mixup alpha=0.2) validation runs against their matching E0 baselines into results/e2_validation.csv."""
import argparse
from pathlib import Path

from scripts.make_t4_tables import load_runs, percent, write


def e2_table(runs, out_dir):
    rows = []
    for (experiment, model, fraction, seed), run in sorted(runs.items()):
        if experiment != "E2":
            continue
        baseline = runs[("E0", model, fraction, seed)]
        if run["split_id"] != baseline["split_id"]:
            raise ValueError(f"E2 run {run['run_id']} used a different split than E0")
        acc_e2 = percent(run["best_val_accuracy"])
        acc_e0 = percent(baseline["best_val_accuracy"])
        rows.append((
            model,
            fraction,
            seed,
            run["config"]["mixup_alpha"],
            run["best_epoch"],
            acc_e2,
            round(run["best_val_loss"], 4),
            acc_e0,
            round(acc_e2 - acc_e0, 2),
            run["environment"]["hardware"],
            run["run_id"],
        ))
    if len(rows) != 4:
        raise ValueError(f"Expected 4 completed E2 runs (vit/resnet18 x 10%/100%), found {len(rows)}")
    write(
        out_dir / "e2_validation.csv",
        (
            "model", "fraction", "seed", "mixup_alpha", "best_epoch",
            "val_accuracy_mixup", "val_loss_mixup", "val_accuracy_e0", "difference",
            "hardware", "run_id",
        ),
        rows,
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--protocol", default="v1")
    args = parser.parse_args()
    runs = load_runs(args.runs_dir, args.protocol)
    e2_table(runs, args.out_dir)


if __name__ == "__main__":
    main()
