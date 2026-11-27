"""Write the week-4 validation tables (E0 over seeds, E1, E3) from completed runs into results/.

Validation only: the test split stays untouched until analysis rules are final.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

from scripts.make_main_table import FRACTIONS, MODELS


def load_runs(runs_dir, protocol):
    runs = {}
    for path in sorted(runs_dir.glob("*/validation.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        config = run["config"]
        if run["status"] != "completed" or config["protocol"] != protocol:
            continue
        key = config["experiment"], config["model"], run["fraction"], run["seed"]
        if key in runs:
            raise ValueError(f"Multiple completed runs for {key}: {runs[key]['run_id']}, {run['run_id']}")
        runs[key] = run
    return runs


def best_entry(run):
    return next(entry for entry in run["history"] if entry["epoch"] == run["best_epoch"])


def percent(value):
    return round(100 * value, 2)


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(path)


def e0_tables(runs, seeds, out_dir):
    cells = {}
    per_run = []
    sources = set()
    for model in MODELS:
        for fraction in FRACTIONS:
            cell = [runs[("E0", model, fraction, seed)] for seed in seeds if ("E0", model, fraction, seed) in runs]
            if len(cell) != len(seeds):
                raise ValueError(f"E0 {model} {fraction:.0%} has {len(cell)} of {len(seeds)} seeds")
            cells[model, fraction] = [percent(run["best_val_accuracy"]) for run in cell]
            for run in cell:
                sources.add((run["source_id"], run["split_id"]))
                per_run.append((model, fraction, run["seed"], run["best_epoch"], percent(run["best_val_accuracy"]),
                                round(run["best_val_loss"], 4), run["environment"]["hardware"], run["run_id"]))
    if len(sources) != 1:
        raise ValueError("E0 runs differ in training source or split")
    write(out_dir / "e0_runs.csv", ("model", "fraction", "seed", "best_epoch", "val_accuracy", "val_loss",
                                    "hardware", "run_id"), per_run)
    summary = []
    for model in MODELS:
        full = statistics.mean(cells[model, 1.0])
        for fraction in FRACTIONS:
            values = cells[model, fraction]
            summary.append((model, fraction, len(values), round(statistics.mean(values), 2),
                            round(statistics.stdev(values), 2), *values, round(full - statistics.mean(values), 2)))
    write(out_dir / "e0_summary.csv", ("model", "fraction", "seeds", "mean_val_accuracy", "std_val_accuracy",
                                       *(f"seed{seed}" for seed in seeds), "drop_from_100"), summary)


def e1_table(runs, out_dir):
    rows = []
    for (experiment, model, fraction, seed), run in sorted(runs.items()):
        if experiment != "E1":
            continue
        baseline = runs[("E0", model, fraction, seed)]
        if run["source_id"] != baseline["source_id"] or run["config"]["use_pos"]:
            raise ValueError(f"E1 run {run['run_id']} does not match its E0 baseline")
        rows.append((model, fraction, seed, run["best_epoch"], percent(run["best_val_accuracy"]),
                     round(run["best_val_loss"], 4), percent(baseline["best_val_accuracy"]),
                     round(percent(run["best_val_accuracy"]) - percent(baseline["best_val_accuracy"]), 2),
                     run["run_id"]))
    write(out_dir / "e1_validation.csv", ("model", "fraction", "seed", "best_epoch", "val_accuracy_no_pos",
                                          "val_loss_no_pos", "val_accuracy_e0", "difference", "run_id"), rows)


def e3_table(runs, out_dir):
    rows = []
    for (experiment, model, fraction, seed), run in sorted(runs.items()):
        if experiment != "E3":
            continue
        best = best_entry(run)
        vit = runs[("E0", "vit", fraction, seed)]
        rows.append((seed, run["best_epoch"], percent(run["best_val_accuracy"]), percent(best["val_cls_accuracy"]),
                     percent(best["val_dist_accuracy"]), percent(best["val_teacher_agreement"]),
                     percent(run["teacher"]["best_val_accuracy"]), percent(vit["best_val_accuracy"]),
                     round(percent(run["best_val_accuracy"]) - percent(vit["best_val_accuracy"]), 2),
                     run["teacher"]["run_id"], run["run_id"]))
    write(out_dir / "e3_validation.csv", ("seed", "best_epoch", "val_accuracy", "val_cls_accuracy",
                                          "val_dist_accuracy", "teacher_agreement", "teacher_val_accuracy",
                                          "vit_e0_val_accuracy", "difference_vs_vit", "teacher_run_id", "run_id"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--protocol", default="v1")
    args = parser.parse_args()
    runs = load_runs(args.runs_dir, args.protocol)
    e0_tables(runs, (0, 1, 2), args.out_dir)
    e1_table(runs, args.out_dir)
    e3_table(runs, args.out_dir)


if __name__ == "__main__":
    main()
