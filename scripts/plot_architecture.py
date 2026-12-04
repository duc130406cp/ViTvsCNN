"""Generate side-by-side architecture overview diagram for ViT (+DeiT) and CIFAR ResNet-18."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#eef4fc",
             edgecolor="#2b5c8f", lw=1.3, linestyle="-", title_size=10.2, sub_size=8.8):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=lw, linestyle=linestyle, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#1a1a1a", zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=sub_size, color="#333333", linespacing=1.18, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#1a1a1a", zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#444444", linestyle="-", lw=1.2):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        color=color, linestyle=linestyle, linewidth=lw, zorder=2,
    )
    ax.add_patch(arr)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9.2, 3.85), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.45)
    ax.axis("off")

    # Panel (a): ViT / DeiT
    ax.text(0.10, 4.22, "(a) ViT nhỏ (d=192, 6 block, 2,69M tham số; DeiT E3: 2,70M) — tự cài đặt",
            fontsize=10.2, fontweight="bold", color="#1b4965", va="center")

    y_vit = 2.94
    h_vit = 0.98

    # Input
    draw_box(ax, 0.10, y_vit, 0.92, h_vit, "Ảnh vào", "32×32×3",
             facecolor="#f4f4f4", edgecolor="#555555", title_size=9.2, sub_size=8.0)
    # Patch Embed
    draw_box(ax, 1.20, y_vit, 1.44, h_vit, "Patch Embed", "Conv 4×4, s=4\n64 patch, d=192",
             facecolor="#e3f0fb", edgecolor="#2b5c8f", title_size=9.2, sub_size=7.9)
    # Tokens + PE
    draw_box(ax, 2.82, y_vit, 1.66, h_vit, "+ [CLS] & PE", "65×192 (E1: bỏ PE)\nE3: +[DIST] → 66×192",
             facecolor="#d7e8fa", edgecolor="#2b5c8f", title_size=9.2, sub_size=7.9)
    # 6x Transformer Blocks
    draw_box(ax, 4.66, y_vit - 0.05, 2.74, h_vit + 0.10,
             "6× Pre-LN Block",
             "LN → 4-head MHSA (d_h=48) → +\nLN → MLP (192→768→192, GELU) → +",
             facecolor="#cfe2f7", edgecolor="#1b4965", lw=1.6, title_size=9.2, sub_size=7.8)
    # Final LN
    draw_box(ax, 7.58, y_vit + 0.10, 0.70, 0.78, "LN\ncuối", "",
             facecolor="#e3f0fb", edgecolor="#2b5c8f", title_size=8.8, sub_size=7.6)
    # CLS Head
    draw_box(ax, 8.46, y_vit + 0.22, 1.00, 0.66, "CLS Head", "192→10",
             facecolor="#e3f0fb", edgecolor="#2b5c8f", title_size=8.6, sub_size=7.6)
    # Output
    draw_box(ax, 9.64, y_vit + 0.05, 0.76, 0.82, "Logits", "10 lớp",
             facecolor="#f4f4f4", edgecolor="#555555", title_size=8.8, sub_size=7.6)

    # Dashed DeiT distillation branch from Final LN
    draw_box(ax, 7.26, 1.94, 3.14, 0.72, "E3 DeiT: Dist Head (192→10)",
             "Teacher 10%; suy luận: ½(p_cls + p_dist)",
             facecolor="#fff3e0", edgecolor="#c76d00", linestyle="--", lw=1.2,
             title_size=8.4, sub_size=7.5)

    # Arrows for ViT
    draw_arrow(ax, 1.02, y_vit + h_vit / 2, 1.20, y_vit + h_vit / 2)
    draw_arrow(ax, 2.64, y_vit + h_vit / 2, 2.82, y_vit + h_vit / 2)
    draw_arrow(ax, 4.48, y_vit + h_vit / 2, 4.66, y_vit + h_vit / 2)
    draw_arrow(ax, 7.40, y_vit + h_vit / 2, 7.58, y_vit + h_vit / 2)
    draw_arrow(ax, 8.28, y_vit + 0.55, 8.46, y_vit + 0.55)
    draw_arrow(ax, 9.46, y_vit + 0.55, 9.64, y_vit + 0.55)
    draw_arrow(ax, 7.93, y_vit + 0.10, 7.93, 2.66, color="#c76d00", linestyle="--")
    draw_arrow(ax, 10.02, 2.66, 10.02, y_vit + 0.05, color="#c76d00", linestyle="--")

    # Separator line
    ax.plot([0.10, 10.40], [1.74, 1.74], color="#cccccc", linestyle=":", linewidth=1.0)

    # Panel (b): ResNet-18 CIFAR
    ax.text(0.10, 1.48, "(b) ResNet-18 điều chỉnh cho CIFAR (2,80M tham số) — tự cài đặt",
            fontsize=10.2, fontweight="bold", color="#2d6a4f", va="center")

    y_cnn = 0.22
    h_cnn = 0.98

    draw_box(ax, 0.10, y_cnn, 0.92, h_cnn, "Ảnh vào", "32×32×3",
             facecolor="#f4f4f4", edgecolor="#555555", title_size=9.2, sub_size=8.0)
    draw_box(ax, 1.22, y_cnn, 1.50, h_cnn, "CIFAR Stem", "Conv 3×3, s=1\nBN+ReLU (no Pool)",
             facecolor="#e6f4ea", edgecolor="#2d6a4f", title_size=9.2, sub_size=7.9)
    draw_box(ax, 2.92, y_cnn, 1.16, h_cnn, "Stage 1", "2× ResBlock\n32 ch, 32×32",
             facecolor="#d4edda", edgecolor="#2d6a4f", title_size=9.2, sub_size=7.9)
    draw_box(ax, 4.28, y_cnn, 1.16, h_cnn, "Stage 2", "2× ResBlock\n64 ch, 16×16",
             facecolor="#d4edda", edgecolor="#2d6a4f", title_size=9.2, sub_size=7.9)
    draw_box(ax, 5.64, y_cnn, 1.16, h_cnn, "Stage 3", "2× ResBlock\n128 ch, 8×8",
             facecolor="#d4edda", edgecolor="#2d6a4f", title_size=9.2, sub_size=7.9)
    draw_box(ax, 7.00, y_cnn, 1.16, h_cnn, "Stage 4", "2× ResBlock\n256 ch, 4×4",
             facecolor="#d4edda", edgecolor="#2d6a4f", title_size=9.2, sub_size=7.9)
    draw_box(ax, 8.36, y_cnn, 0.92, h_cnn, "GAP", "4×4→1×1\n256 dim",
             facecolor="#e6f4ea", edgecolor="#2d6a4f", title_size=9.0, sub_size=7.8)
    draw_box(ax, 9.48, y_cnn, 0.92, h_cnn, "Linear", "256→10\nLogits",
             facecolor="#f4f4f4", edgecolor="#555555", title_size=9.0, sub_size=7.8)

    # Arrows for ResNet-18
    for (x1, x2) in [(1.02, 1.22), (2.72, 2.92), (4.08, 4.28),
                     (5.44, 5.64), (6.80, 7.00), (8.16, 8.36), (9.28, 9.48)]:
        draw_arrow(ax, x1, y_cnn + h_cnn / 2, x2, y_cnn + h_cnn / 2)

    out_dir = Path("report/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.15)
    fig.savefig(out_dir / "architecture_overview.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "architecture_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved architecture_overview.pdf and .png")


if __name__ == "__main__":
    main()
