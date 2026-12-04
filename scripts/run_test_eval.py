"""Evaluate all 27 locked confirmation runs (E0-E3) on CIFAR-10 test once and write summary tables."""
import argparse
import statistics
from pathlib import Path

import torch
from matplotlib import pyplot as plt

from scripts.make_main_table import FRACTIONS, MODELS
from scripts.make_t4_tables import load_runs, percent, write
from src.eval import test_run


def evaluate_all(runs, runs_dir, data_dir, device, workers):
    expected_counts = {"E0": 18, "E1": 2, "E2": 4, "E3": 3}
    by_exp = {exp: [] for exp in expected_counts}
    splits = set()
    for key, run in sorted(runs.items()):
        exp = key[0]
        if exp in by_exp:
            by_exp[exp].append((key, run))
            splits.add(run["split_id"])
    for exp, count in expected_counts.items():
        if len(by_exp[exp]) != count:
            raise ValueError(f"Expected {count} completed {exp} runs, found {len(by_exp[exp])}")
    if len(splits) != 1:
        raise ValueError("Confirmation runs differ in split_id")

    log_lines = []
    results = {}
    for exp in ("E0", "E1", "E2", "E3"):
        for key, run in by_exp[exp]:
            res = test_run(runs_dir / run["run_id"], data_dir, device, workers)
            results[key] = res
            eval_hw = res.get("hardware", "unknown")
            line = (f"{exp} {key[1]:8s} {key[2]*100:3.0f}% s{key[3]}  "
                    f"val={percent(run['best_val_accuracy']):5.2f}%  "
                    f"test={percent(res['accuracy']):5.2f}%  loss={res['loss']:.4f}  "
                    f"train_hw={run['environment']['hardware']}  eval_dev={res['device']}  eval_hw={eval_hw}  id={run['run_id']}")
            log_lines.append(line)
            print(line, flush=True)
    return results, log_lines, next(iter(splits))


def write_test_tables(runs, test_results, out_dir):
    all_rows = []
    for key in sorted(test_results):
        exp, model, fraction, seed = key
        run = runs[key]
        res = test_results[key]
        all_rows.append((
            exp, model, fraction, seed, run["best_epoch"],
            percent(run["best_val_accuracy"]), percent(res["accuracy"]), round(res["loss"], 4),
            run["environment"]["hardware"], run["run_id"],
        ))
    write(out_dir / "test_all_runs.csv", (
        "experiment", "model", "fraction", "seed", "best_epoch",
        "val_accuracy", "test_accuracy", "test_loss", "hardware", "run_id",
    ), all_rows)

    seeds = (0, 1, 2)
    e0_cells = {}
    for model in MODELS:
        for fraction in FRACTIONS:
            e0_cells[model, fraction] = [percent(test_results[("E0", model, fraction, s)]["accuracy"]) for s in seeds]
    e0_summary = []
    for model in MODELS:
        full = statistics.mean(e0_cells[model, 1.0])
        for fraction in FRACTIONS:
            vals = e0_cells[model, fraction]
            e0_summary.append((
                model, fraction, len(vals), round(statistics.mean(vals), 2),
                round(statistics.stdev(vals), 2), *vals, round(full - statistics.mean(vals), 2),
            ))
    write(out_dir / "test_e0_summary.csv", (
        "model", "fraction", "seeds", "mean_test_accuracy", "std_test_accuracy",
        "seed0", "seed1", "seed2", "drop_from_100",
    ), e0_summary)

    e1_rows = []
    for fraction in (0.1, 1.0):
        t_e1 = test_results[("E1", "vit", fraction, 0)]
        t_e0 = test_results[("E0", "vit", fraction, 0)]
        acc_e1, acc_e0 = percent(t_e1["accuracy"]), percent(t_e0["accuracy"])
        e1_rows.append(("vit", fraction, 0, acc_e1, round(t_e1["loss"], 4), acc_e0,
                        round(acc_e1 - acc_e0, 2), t_e1["run_id"]))
    write(out_dir / "test_e1_summary.csv", (
        "model", "fraction", "seed", "test_accuracy_no_pos", "test_loss_no_pos",
        "test_accuracy_e0", "difference", "run_id",
    ), e1_rows)

    e2_rows = []
    for model in ("resnet18", "vit"):
        for fraction in (0.1, 1.0):
            t_e2 = test_results[("E2", model, fraction, 0)]
            t_e0 = test_results[("E0", model, fraction, 0)]
            acc_e2, acc_e0 = percent(t_e2["accuracy"]), percent(t_e0["accuracy"])
            e2_rows.append((model, fraction, 0, 0.2, acc_e2, round(t_e2["loss"], 4), acc_e0,
                            round(acc_e2 - acc_e0, 2), t_e2["run_id"]))
    write(out_dir / "test_e2_summary.csv", (
        "model", "fraction", "seed", "mixup_alpha", "test_accuracy_mixup", "test_loss_mixup",
        "test_accuracy_e0", "difference", "run_id",
    ), e2_rows)

    e3_rows = []
    for s in seeds:
        t_e3 = test_results[("E3", "vit_deit", 0.1, s)]
        t_vit = test_results[("E0", "vit", 0.1, s)]
        t_cnn = test_results[("E0", "resnet18", 0.1, s)]
        acc_e3, acc_vit, acc_cnn = percent(t_e3["accuracy"]), percent(t_vit["accuracy"]), percent(t_cnn["accuracy"])
        e3_rows.append((
            s, acc_e3, percent(t_e3["cls_accuracy"]), percent(t_e3["dist_accuracy"]),
            round(t_e3["loss"], 4), acc_cnn, acc_vit, round(acc_e3 - acc_vit, 2), t_e3["run_id"],
        ))
    write(out_dir / "test_e3_summary.csv", (
        "seed", "test_accuracy", "test_cls_accuracy", "test_dist_accuracy",
        "test_loss", "teacher_test_accuracy", "vit_e0_test_accuracy", "difference_vs_vit", "run_id",
    ), e3_rows)

    return e0_cells, [percent(test_results[("E3", "vit_deit", 0.1, s)]["accuracy"]) for s in seeds]


def plot_scaling(e0_cells, e3_vals, out_path):
    xs = [10, 50, 100]
    fig, ax = plt.subplots(figsize=(4.2, 2.85), layout="constrained")
    for model, label, color, marker in (
        ("resnet18", "ResNet-18 (E0)", "#9b4522", "s"),
        ("vit", "ViT (E0)", "#17588c", "o"),
    ):
        means = [statistics.mean(e0_cells[model, f]) for f in FRACTIONS]
        stds = [statistics.stdev(e0_cells[model, f]) for f in FRACTIONS]
        ax.errorbar(xs, means, yerr=stds, color=color, marker=marker, linewidth=1.8, markersize=4.5, capsize=3.5, label=label)
        for x, m in zip(xs, means):
            offset = (0, -11) if (model == "vit" and x == 10) else (0, 6)
            va = "top" if (model == "vit" and x == 10) else "bottom"
            lbl = f"{m:.2f}%".replace(".", ",")
            ax.annotate(lbl, (x, m), textcoords="offset points", xytext=offset,
                        ha="center", va=va, fontsize=8.3, color=color)
    e3_mean, e3_std = statistics.mean(e3_vals), statistics.stdev(e3_vals)
    e3_m_str = f"{e3_mean:.2f}".replace(".", ",")
    e3_s_str = f"{e3_std:.2f}".replace(".", ",")
    ax.errorbar([10], [e3_mean], yerr=[e3_std], color="#2a8a57", marker="D", markersize=5.8,
                markeredgecolor="#1b5e3a", markeredgewidth=0.8, zorder=5,
                capsize=3.5, linestyle="none", label=f"ViT + DeiT (E3, 10%): {e3_m_str}±{e3_s_str}%")
    ax.annotate(f"E3: {e3_m_str}%", (10, e3_mean), textcoords="offset points", xytext=(0, 22),
                ha="center", va="bottom", fontsize=8.3, color="#2a8a57",
                arrowprops=dict(arrowstyle="->", color="#2a8a57", lw=0.9, shrinkA=0, shrinkB=5))
    ax.set_title("Top-1 Test Accuracy theo lượng dữ liệu (mean ± std, 3 seed)", fontsize=8.8)
    ax.set_xlabel("Tỷ lệ dữ liệu huấn luyện (%)", fontsize=8.8)
    ax.set_ylabel("Test Accuracy (%)", fontsize=8.8)
    ax.set(xticks=xs, xlim=(0, 108), ylim=(38, 96))
    ax.tick_params(labelsize=8.3)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=7.6, loc="lower right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(out_path)
    print(out_path.with_suffix(".png"))


def write_log(log_path, split_hash, log_lines, e0_cells, e3_vals):
    vit10_mean = statistics.mean(e0_cells["vit", 0.1])
    e3_mean, e3_std = statistics.mean(e3_vals), statistics.stdev(e3_vals)
    summary = [
        f"protocol=v1 split_id={split_hash} runs={len(log_lines)}",
        *log_lines,
        f"E3_test_mean_std={e3_mean:.2f}+-{e3_std:.2f}%  ViT10_E0_mean={vit10_mean:.2f}%  diff={e3_mean - vit10_mean:+.2f}pp",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(log_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--protocol", default="v1")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--figure", type=Path, default=Path("report/figures/e0_test_scaling.pdf"))
    parser.add_argument("--log", type=Path, default=Path("results/test_eval_log.txt"))
    args = parser.parse_args()

    runs = load_runs(args.runs_dir, args.protocol)
    test_results, log_lines, split_hash = evaluate_all(
        runs, args.runs_dir, args.data_dir, torch.device(args.device), args.workers,
    )
    e0_cells, e3_vals = write_test_tables(runs, test_results, args.out_dir)
    plot_scaling(e0_cells, e3_vals, args.figure)
    write_log(args.log, split_hash, log_lines, e0_cells, e3_vals)


if __name__ == "__main__":
    main()
