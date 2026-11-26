import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from src.data import cifar_transform, read_splits, split_id
from src.experiment import save_json
from src.models import ViT


def attention_rollout(layers):
    tokens = layers[0].shape[-1]
    identity = torch.eye(tokens, device=layers[0].device)
    rollout = identity
    for layer in layers:
        weights = layer.float().mean(dim=1) + identity
        rollout = (weights / weights.sum(dim=-1, keepdim=True)) @ rollout
    return rollout[:, 0, 1:]


def mean_attention_distance(layers):
    grid = math.isqrt(layers[0].shape[-1] - 1)
    axis = torch.arange(grid, device=layers[0].device, dtype=torch.float32)
    centers = torch.cartesian_prod(axis, axis)
    distances = torch.cdist(centers, centers) / (grid * math.sqrt(2))
    result = []
    for layer in layers:
        weights = layer[:, :, 1:, 1:].float()
        patch_mass = weights.sum(dim=-1)
        weighted = (weights * distances).sum(dim=-1)
        result.append((weighted / patch_mass.clamp_min(torch.finfo(weights.dtype).tiny)).mean(dim=-1))
    return torch.stack(result, dim=1)


@torch.inference_mode()
def analyze(run_dir, data_dir, device):
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    config = metadata["config"]
    if config["model"] != "vit":
        raise ValueError("Attention analysis requires a ViT checkpoint")
    model = ViT(use_pos=config["use_pos"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    dataset = CIFAR10(data_dir, train=True, transform=cifar_transform())
    splits = read_splits(data_dir / "splits.npz", dataset.targets)
    if split_id(splits) != metadata["split_id"]:
        raise ValueError("Validation split does not match the checkpoint")
    indices = splits["validation"].reshape(10, 500)[:, :50].ravel()
    loader = DataLoader(Subset(dataset, indices), batch_size=32)
    distances = []
    sample = None
    for images, labels in loader:
        logits, layers = model(images.to(device), return_attn=True)
        distances.append(mean_attention_distance(layers).cpu())
        if sample is None:
            sample = {
                "index": int(indices[0]), "label": int(labels[0]), "prediction": logits[0].argmax().item(),
                "rollout": attention_rollout(layers)[0].reshape(8, 8).tolist(),
            }
    return {
        "run_id": metadata["run_id"], "best_epoch": checkpoint["validation"]["epoch"],
        "split_id": metadata["split_id"], "validation_indices": indices.tolist(),
        "mean_attention_distance": torch.cat(distances).mean(dim=0).tolist(), "sample": sample,
    }


def save_figure(result, data_dir, path):
    from matplotlib import pyplot as plt

    sample = result["sample"]
    dataset = CIFAR10(data_dir, train=True)
    image, _ = dataset[sample["index"]]
    figure, axes = plt.subplots(1, 3, figsize=(8, 2.6), layout="constrained")
    axes[0].imshow(image)
    axes[0].set_title(f"True: {dataset.classes[sample['label']]}")
    background = axes[1].imshow(image)
    axes[1].imshow(sample["rollout"], alpha=0.65, cmap="magma", extent=background.get_extent(), interpolation="nearest")
    axes[1].set_title(f"Predicted: {dataset.classes[sample['prediction']]}")
    for axis in axes[:2]:
        axis.set_axis_off()
    heatmap = axes[2].imshow(result["mean_attention_distance"], aspect="auto", cmap="viridis")
    axes[2].set_title("Attention distance")
    axes[2].set(xticks=range(4), xticklabels=range(1, 5), yticks=range(6), yticklabels=range(1, 7),
                xlabel="Head", ylabel="Block")
    figure.colorbar(heatmap, ax=axes[2])
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Analyze ViT attention on 500 balanced validation images")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    result = analyze(args.run_dir, args.data_dir, torch.device(args.device))
    if args.figure:
        save_figure(result, args.data_dir, args.figure)
    if args.output:
        save_json(args.output, result)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
