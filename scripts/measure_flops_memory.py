"""Static compute cost of the compared models: FLOPs/MACs per image and peak GPU memory while training.

FLOPs are counted with torch.utils.flop_counter.FlopCounterMode on one 1x3x32x32 input with the model in
eval mode (fp32, no grad). The counter covers matmul/conv/attention kernels (the ops that dominate cost);
elementwise ops, softmax, LayerNorm, BatchNorm and GELU are not counted. Units: FLOPs per image, where one
multiply-add = 2 FLOPs, so MACs = FLOPs / 2. Values are also reported in GFLOPs/GMACs (1e9).

Peak memory runs `--steps` training steps (default 20) on random data with the batch size and AMP setting
of the protocol config, after torch.cuda.reset_peak_memory_stats(), then reads torch.cuda.max_memory_allocated
and max_memory_reserved in MiB (2**20 bytes). The peak includes weights, gradients, AdamW states, activations
and the input batch. The E3 step also runs the frozen ResNet-18 teacher forward, as src.distill does; the
teacher is randomly initialised because its weights do not change memory. All models use the
src.experiment AdamW (fused on CUDA); src.distill only groups weight decay differently, which does not change memory. Without CUDA the memory columns
are left empty.

No dataset, checkpoint or test split is read. Run:  python -m scripts.measure_flops_memory [--device cuda]
"""
import argparse
import csv
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from src.deit import DistilledViT, HardDistillationLoss
from src.experiment import make_optimizer
from src.models import ResNet18, ViT

MODELS = {
    # name: (experiment, config file, builder)
    "vit": ("E0", "configs/vit_e0.json", ViT),
    "resnet18": ("E0", "configs/resnet18_e0.json", ResNet18),
    "vit_deit": ("E3", "configs/vit_deit_e3.json", DistilledViT),
}
MIB = 2**20


class _Config:
    def __init__(self, values):
        self.lr, self.weight_decay = values["lr"], values["weight_decay"]


def count_flops(model):
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(torch.randn(1, 3, 32, 32))
    return counter.get_total_flops()


def peak_memory(name, config, device, steps, seed):
    torch.manual_seed(seed)
    distilled = name == "vit_deit"
    model = MODELS[name][2]().to(device, memory_format=torch.channels_last).train()
    optimizer = make_optimizer(model, _Config(config))  # same AdamW states as src.distill; grouping only changes decay
    criterion = HardDistillationLoss(ResNet18().to(device, memory_format=torch.channels_last)) if distilled else None
    amp = config["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    batch = config["batch_size"]

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(steps):
        images = torch.randn(batch, 3, 32, 32, device=device).contiguous(memory_format=torch.channels_last)
        labels = torch.randint(0, 10, (batch,), device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            outputs = model(images)
            if distilled:
                loss = criterion(outputs, images, labels)[0]
        if not distilled:
            loss = nn.functional.cross_entropy(outputs.float(), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize(device)
    allocated = torch.cuda.max_memory_allocated(device) / MIB
    reserved = torch.cuda.max_memory_reserved(device) / MIB
    del model, optimizer, criterion, scaler
    torch.cuda.empty_cache()
    return allocated, reserved, amp, batch


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure FLOPs/MACs per image and peak training GPU memory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/cost_flops_memory.csv"))
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("Expected at least one step")
    device = torch.device(args.device)
    if device.type != "cuda":
        print("CUDA unavailable: measuring FLOPs only, memory columns left empty.", flush=True)

    rows = []
    for name, (experiment, config_path, builder) in MODELS.items():
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        torch.manual_seed(args.seed)
        model = builder()
        flops = count_flops(model)
        row = {
            "model": name, "experiment": experiment, "parameters": sum(p.numel() for p in model.parameters()),
            "input": "1x3x32x32", "flops_per_image": flops, "macs_per_image": flops // 2,
            "gflops_per_image": flops / 1e9, "gmacs_per_image": flops / 2e9,
            "train_steps": "", "batch_size": "", "amp": "", "peak_allocated_mib": "", "peak_reserved_mib": "",
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
        }
        del model
        if device.type == "cuda":
            allocated, reserved, amp, batch = peak_memory(name, config, device, args.steps, args.seed)
            if not all(map(math.isfinite, (allocated, reserved))):
                raise FloatingPointError(f"Nonfinite memory reading for {name}")
            row.update(train_steps=args.steps, batch_size=batch, amp=amp,
                       peak_allocated_mib=round(allocated, 1), peak_reserved_mib=round(reserved, 1))
        rows.append(row)
        print(f"{name:9s} params {row['parameters']:>10,d}  {row['gflops_per_image']:.4f} GFLOPs "
              f"({row['gmacs_per_image']:.4f} GMACs)/image  peak alloc {row['peak_allocated_mib'] or '-'} MiB",
              flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
