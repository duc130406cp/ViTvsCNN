"""Grad-CAM for ResNet-18, confusion matrix, per-class error analysis, and 4-group sample selection."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from scripts.make_t4_tables import load_runs
from src.data import cifar_transform, read_splits, split_id
from src.experiment import save_json
from src.models import ResNet18, ViT


GROUPS = ("both_correct", "cnn_only", "vit_only", "both_wrong")
GROUP_TITLES = {
    "both_correct": "Cả hai đúng",
    "cnn_only": "Chỉ CNN đúng",
    "vit_only": "Chỉ ViT đúng",
    "both_wrong": "Cả hai sai",
}


class ResNetGradCAM:
    """Grad-CAM hooked on the final residual stage (4x4x256 feature map for 32x32 CIFAR-10)."""

    def __init__(self, model: ResNet18):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        target_layer = self.model.stages[-1]
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def close(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __call__(self, image_tensor, target_class=None):
        """Return (cam_4x4_numpy, predicted_class, confidence, probs_numpy) for a single [1,3,32,32] tensor."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor)
        probs = logits.detach().float().softmax(dim=-1)[0]
        pred = int(probs.argmax().item())
        cls_idx = pred if target_class is None else int(target_class)
        score = logits[0, cls_idx]
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).relu()[0]
        cam = cam.float().cpu().numpy()
        max_val = float(cam.max())
        if max_val > 1e-12:
            cam = cam / max_val
        return cam, pred, float(probs[pred].item()), probs.cpu().numpy()


def load_model(run_dir, model_name, device):
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model = (ResNet18() if model_name == "resnet18" else ViT(use_pos=ckpt["metadata"]["config"].get("use_pos", True)))
    model.load_state_dict(ckpt["model"])
    return model.to(device, memory_format=torch.channels_last).eval(), ckpt["metadata"]


@torch.inference_mode()
def predict_dataset(model, dataset, indices, device, batch_size=512):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, pin_memory=device.type == "cuda")
    amp = device.type == "cuda"
    preds, confs, labels = [], [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
        probs = logits.float().softmax(dim=-1).cpu()
        conf, pred = probs.max(dim=-1)
        preds.append(pred.numpy())
        confs.append(conf.numpy())
        labels.append(targets.numpy())
    return np.concatenate(preds), np.concatenate(confs), np.concatenate(labels)


def confusion_matrix_np(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def select_four_groups(indices, labels, cnn_preds, cnn_confs, vit_preds, vit_confs, classes, per_group=2):
    """Deterministically pick representative examples from each of the 4 agreement/error groups."""
    buckets = {g: [] for g in GROUPS}
    for pos, (idx, y, cp, cc, vp, vc) in enumerate(zip(indices, labels, cnn_preds, cnn_confs, vit_preds, vit_confs)):
        cnn_ok = int(cp) == int(y)
        vit_ok = int(vp) == int(y)
        if cnn_ok and vit_ok:
            group = "both_correct"
            score = float(min(cc, vc))
        elif cnn_ok and not vit_ok:
            group = "cnn_only"
            score = float(cc + vc)
        elif not cnn_ok and vit_ok:
            group = "vit_only"
            score = float(vc + cc)
        else:
            group = "both_wrong"
            score = float(cc + vc)
        buckets[group].append({
            "index": int(idx),
            "val500_pos": int(pos),
            "group": group,
            "true_label": int(y),
            "true_class": classes[int(y)],
            "cnn_pred": int(cp),
            "cnn_class": classes[int(cp)],
            "cnn_conf": round(float(cc), 4),
            "vit_pred": int(vp),
            "vit_class": classes[int(vp)],
            "vit_conf": round(float(vc), 4),
            "_score": score,
        })

    selected = {}
    counts = {g: len(buckets[g]) for g in GROUPS}
    for group in GROUPS:
        ordered = sorted(buckets[group], key=lambda item: (-item["_score"], item["index"]))
        chosen, seen_classes = [], set()
        for item in ordered:
            if item["true_label"] not in seen_classes:
                chosen.append(item)
                seen_classes.add(item["true_label"])
            if len(chosen) == per_group:
                break
        if len(chosen) < per_group:
            for item in ordered:
                if item not in chosen:
                    chosen.append(item)
                if len(chosen) == per_group:
                    break
        selected[group] = [{k: v for k, v in item.items() if k != "_score"} for item in chosen]
    return selected, counts


def save_gradcam_figure(selected, raw_dataset, gradcam_maps, out_path):
    per_group = max(len(v) for v in selected.values())
    fig, axes = plt.subplots(len(GROUPS), per_group * 2, figsize=(per_group * 4.4, 7.6), layout="constrained")
    for row, group in enumerate(GROUPS):
        items = selected[group]
        for col_idx, item in enumerate(items):
            img, _ = raw_dataset[item["index"]]
            cam = gradcam_maps[item["index"]]
            ax_img = axes[row, col_idx * 2]
            ax_cam = axes[row, col_idx * 2 + 1]
            ax_img.imshow(img)
            ax_img.set_title(
                f"{GROUP_TITLES[group]}\nTrue: {item['true_class']} (#{item['index']})",
                fontsize=8,
            )
            bg = ax_cam.imshow(img)
            ax_cam.imshow(cam, alpha=0.58, cmap="jet", extent=bg.get_extent(), interpolation="bilinear")
            ax_cam.set_title(
                f"CNN: {item['cnn_class']} ({item['cnn_conf']:.2f})\nViT: {item['vit_class']} ({item['vit_conf']:.2f})",
                fontsize=7.5,
            )
            ax_img.set_axis_off()
            ax_cam.set_axis_off()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(out_path)
    print(out_path.with_suffix(".png"))


def save_confusion_figure(cm_cnn, cm_vit, classes, out_path, fraction=1.0, seed=0):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), layout="constrained")
    titles = (f"ResNet-18 ({fraction:.0%}, seed {seed})", f"ViT ({fraction:.0%}, seed {seed})")
    for ax, cm, title in zip(axes, (cm_cnn, cm_vit), titles):
        norm = cm / cm.sum(axis=1, keepdims=True) * 100.0
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(title, fontsize=9.0)
        ax.set_xticks(range(10), classes, rotation=42, ha="right", fontsize=7.5)
        ax.set_yticks(range(10), classes, fontsize=7.5)
        ax.set_xlabel("Dự đoán", fontsize=8.5)
        ax.set_ylabel("Nhãn thật", fontsize=8.5)
        for i in range(10):
            for j in range(10):
                val = norm[i, j]
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7.4,
                        color="white" if val > 55 else "black")
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("Tỉ lệ theo lớp (%)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)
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
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-group", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-samples", type=Path, default=Path("results/error_samples_val.json"))
    parser.add_argument("--out-class-errors", type=Path)
    parser.add_argument("--out-gradcam", type=Path, default=Path("report/figures/gradcam_4groups_val.pdf"))
    parser.add_argument("--out-cm", type=Path, default=Path("report/figures/confusion_matrix_val.pdf"))
    args = parser.parse_args()

    device = torch.device(args.device)
    runs = load_runs(args.runs_dir, args.protocol)
    cnn_run = runs[("E0", "resnet18", args.fraction, args.seed)]
    vit_run = runs[("E0", "vit", args.fraction, args.seed)]

    dataset = CIFAR10(args.data_dir, train=True, transform=cifar_transform())
    raw_dataset = CIFAR10(args.data_dir, train=True)
    splits = read_splits(args.data_dir / "splits.npz", dataset.targets)
    sid = split_id(splits)
    if sid != cnn_run["split_id"] or sid != vit_run["split_id"]:
        raise ValueError("Split mismatch between data/splits.npz and checkpoints")

    cnn_model, _ = load_model(args.runs_dir / cnn_run["run_id"], "resnet18", device)
    vit_model, _ = load_model(args.runs_dir / vit_run["run_id"], "vit", device)

    val_all = splits["validation"]
    cnn_p_all, _, y_all = predict_dataset(cnn_model, dataset, val_all, device)
    vit_p_all, _, _ = predict_dataset(vit_model, dataset, val_all, device)
    cm_cnn = confusion_matrix_np(y_all, cnn_p_all)
    cm_vit = confusion_matrix_np(y_all, vit_p_all)
    save_confusion_figure(cm_cnn, cm_vit, dataset.classes, args.out_cm, args.fraction, args.seed)

    out_class_errors = args.out_class_errors or (Path("results/val_class_errors.csv") if args.fraction == 1.0 else None)
    if out_class_errors is not None:
        extra_10 = {}
        if ("E0", "resnet18", 0.1, args.seed) in runs and ("E0", "vit", 0.1, args.seed) in runs:
            cnn10, _ = load_model(args.runs_dir / runs[("E0", "resnet18", 0.1, args.seed)]["run_id"], "resnet18", device)
            vit10, _ = load_model(args.runs_dir / runs[("E0", "vit", 0.1, args.seed)]["run_id"], "vit", device)
            p_c10, _, _ = predict_dataset(cnn10, dataset, val_all, device)
            p_v10, _, _ = predict_dataset(vit10, dataset, val_all, device)
            extra_10["cnn"] = confusion_matrix_np(y_all, p_c10)
            extra_10["vit"] = confusion_matrix_np(y_all, p_v10)

        out_class_errors.parent.mkdir(parents=True, exist_ok=True)
        with out_class_errors.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow((
                "class_id", "class_name", "samples",
                "cnn_100_acc", "vit_100_acc", "gap_100_cnn_minus_vit",
                "cnn_100_top_confused", "vit_100_top_confused",
                "cnn_10_acc", "vit_10_acc",
            ))
            for c in range(10):
                total = int(cm_cnn[c].sum())
                cnn_acc = round(100.0 * cm_cnn[c, c] / total, 2)
                vit_acc = round(100.0 * cm_vit[c, c] / total, 2)
                row_cnn = cm_cnn[c].copy(); row_cnn[c] = -1
                row_vit = cm_vit[c].copy(); row_vit[c] = -1
                top_c = f"{dataset.classes[int(row_cnn.argmax())]} ({int(row_cnn.max())})"
                top_v = f"{dataset.classes[int(row_vit.argmax())]} ({int(row_vit.max())})"
                c10 = round(100.0 * extra_10["cnn"][c, c] / total, 2) if extra_10 else ""
                v10 = round(100.0 * extra_10["vit"][c, c] / total, 2) if extra_10 else ""
                writer.writerow((c, dataset.classes[c], total, cnn_acc, vit_acc, round(cnn_acc - vit_acc, 2), top_c, top_v, c10, v10))
        print(out_class_errors)

    val500 = splits["validation"].reshape(10, 500)[:, :50].ravel()
    cnn_p500, cnn_c500, y500 = predict_dataset(cnn_model, dataset, val500, device)
    vit_p500, vit_c500, _ = predict_dataset(vit_model, dataset, val500, device)
    selected, counts = select_four_groups(
        val500, y500, cnn_p500, cnn_c500, vit_p500, vit_c500, dataset.classes, per_group=args.per_group,
    )

    gradcam = ResNetGradCAM(cnn_model)
    gradcam_maps = {}
    try:
        for group in GROUPS:
            for item in selected[group]:
                tensor_img, _ = dataset[item["index"]]
                cam, _, _, _ = gradcam(tensor_img.unsqueeze(0).to(device), target_class=item["cnn_pred"])
                gradcam_maps[item["index"]] = cam
                item["gradcam_4x4"] = np.round(cam, 4).tolist()
    finally:
        gradcam.close()

    save_gradcam_figure(selected, raw_dataset, gradcam_maps, args.out_gradcam)

    payload = {
        "split": "validation_500_balanced",
        "split_id": sid,
        "fraction": args.fraction,
        "seed": args.seed,
        "cnn_run_id": cnn_run["run_id"],
        "vit_run_id": vit_run["run_id"],
        "group_counts_on_500": counts,
        "selected_samples": selected,
    }
    save_json(args.out_samples, payload)
    print(args.out_samples)


if __name__ == "__main__":
    main()
