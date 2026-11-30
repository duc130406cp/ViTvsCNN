"""Offline inference demo comparing ResNet-18 (Grad-CAM) and ViT (Attention Rollout) on one image."""
import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from PIL import Image
from torchvision.datasets import CIFAR10

from scripts.make_t4_tables import load_runs
from src.attention import attention_rollout
from src.data import cifar_transform
from src.gradcam import ResNetGradCAM, load_model

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def load_input(image_path, data_dir, index):
    if image_path is not None:
        pil_img = Image.open(image_path).convert("RGB").resize((32, 32))
        true_label = None
    else:
        ds = CIFAR10(data_dir, train=False, download=False)
        pil_img, true_label = ds[index]
    tensor = cifar_transform(train=False)(pil_img).unsqueeze(0)
    return pil_img, tensor, true_label


def run_demo(runs_dir, data_dir, device, index=0, image_path=None, output=Path("report/figures/demo_sample.png"),
             protocol="v1", fraction=1.0, seed=0):
    runs = load_runs(runs_dir, protocol)
    cnn_run = runs[("E0", "resnet18", fraction, seed)]
    vit_run = runs[("E0", "vit", fraction, seed)]
    cnn_model, _ = load_model(runs_dir / cnn_run["run_id"], "resnet18", device)
    vit_model, _ = load_model(runs_dir / vit_run["run_id"], "vit", device)

    pil_img, tensor, true_label = load_input(image_path, data_dir, index)
    tensor_dev = tensor.to(device)

    gradcam = ResNetGradCAM(cnn_model)
    try:
        cam, cnn_pred, cnn_conf, cnn_probs = gradcam(tensor_dev)
    finally:
        gradcam.close()

    with torch.inference_mode():
        logits, layers = vit_model(tensor_dev, return_attn=True)
        vit_probs = logits.float().softmax(dim=-1)[0].cpu().numpy()
        vit_pred = int(vit_probs.argmax())
        vit_conf = float(vit_probs[vit_pred])
        rollout = attention_rollout(layers)[0].reshape(8, 8).cpu().numpy()
        rollout = (rollout - rollout.min()) / max(float(rollout.max() - rollout.min()), 1e-12)

    top_cnn = np.argsort(cnn_probs)[::-1][:3]
    top_vit = np.argsort(vit_probs)[::-1][:3]
    if true_label is not None:
        print(f"Sample test #{index} | True: {CLASSES[true_label]}")
    print("ResNet-18 Top-3:", ", ".join(f"{CLASSES[i]}={cnn_probs[i]*100:.1f}%" for i in top_cnn))
    print("ViT       Top-3:", ", ".join(f"{CLASSES[i]}={vit_probs[i]*100:.1f}%" for i in top_vit))

    fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.8), layout="constrained")
    axes[0].imshow(pil_img)
    title0 = f"True: {CLASSES[true_label]}" if true_label is not None else "Input (32x32)"
    axes[0].set_title(title0, fontsize=9)
    bg1 = axes[1].imshow(pil_img)
    axes[1].imshow(cam, alpha=0.58, cmap="jet", extent=bg1.get_extent(), interpolation="bilinear")
    axes[1].set_title(f"ResNet-18 Grad-CAM\n{CLASSES[cnn_pred]} ({cnn_conf*100:.1f}%)", fontsize=9)
    bg2 = axes[2].imshow(pil_img)
    axes[2].imshow(rollout, alpha=0.62, cmap="magma", extent=bg2.get_extent(), interpolation="nearest")
    axes[2].set_title(f"ViT Rollout\n{CLASSES[vit_pred]} ({vit_conf*100:.1f}%)", fontsize=9)
    for ax in axes[:3]:
        ax.set_axis_off()

    shown = list(dict.fromkeys([*top_cnn[:3], *top_vit[:3]]))[:5]
    y = np.arange(len(shown))
    h = 0.36
    axes[3].barh(y - h / 2, [cnn_probs[i] * 100 for i in shown], height=h, color="#9b4522", label="ResNet-18")
    axes[3].barh(y + h / 2, [vit_probs[i] * 100 for i in shown], height=h, color="#17588c", label="ViT")
    axes[3].set_yticks(y, [CLASSES[i] for i in shown], fontsize=8)
    axes[3].invert_yaxis()
    axes[3].set(xlim=(0, 105), xlabel="Xác suất (%)", title="So sánh xác suất")
    axes[3].legend(frameon=False, fontsize=7.5, loc="lower right")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--index", type=int, default=0, help="CIFAR-10 test image index")
    parser.add_argument("--image", type=Path, help="Optional custom image path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("report/figures/demo_sample.png"))
    args = parser.parse_args()
    run_demo(args.runs_dir, args.data_dir, torch.device(args.device), args.index, args.image, args.output)


if __name__ == "__main__":
    main()
