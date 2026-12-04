"""Generate side-by-side architecture overview diagram for ViT (+DeiT) and CIFAR ResNet-18."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#eef4fc",
             edgecolor="#2b5c8f", lw=1.3, linestyle="-", title_size=9.6, sub_size=8.2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=lw, linestyle=linestyle, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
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
    fig, ax = plt.subplots(figsize=(10.5, 4.35), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # Panel (a): ViT / DeiT
    ax.text(0.10, 4.10, "(a) ViT nhỏ (d=192, 6 block, 2,69M tham số; DeiT E3: 2,70M) — tự cài đặt",
            fontsize=10.5, fontweight="bold", color="#1b4965", va="center")

    y_vit = 2.82
    h_vit = 0.98

    # Input
    draw_box(ax, 0.10, y_vit, 0.98, h_vit, "Ảnh vào", "32×32×3",
             facecolor="#f4f4f4", edgecolor="#555555")
    # Patch Embed
    draw_box(ax, 1.28, y_vit, 1.52, h_vit, "Patch Embed", "Conv 4×4, s=4\n64 patch, d=192",
             facecolor="#e3f0fb", edgecolor="#2b5c8f")
    # Tokens + PE
    draw_box(ax, 3.00, y_vit, 1.76, h_vit, "+ [CLS] & Pos. Emb.", "65×192 (E1: bỏ PE)\nE3: +[DIST] → 66×192",
             facecolor="#d7e8fa", edgecolor="#2b5c8f")
    # 6x Transformer Blocks
    draw_box(ax, 4.96, y_vit - 0.06, 2.76, h_vit + 0.12,
             "6× Pre-LN Transformer Block",
             "LN → 4-head MHSA (d_h=48) → +\nLN → MLP (192→768→192, GELU) → +",
             facecolor="#cfe2f7", edgecolor="#1b4965", lw=1.6)
    # Final LN + CLS head
    draw_box(ax, 7.96, y_vit + 0.12, 1.28, 0.78, "LN + CLS Head", "Linear 192→10",
             facecolor="#e3f0fb", edgecolor="#2b5c8f", title_size=9.2, sub_size=8.0)
    # Output
    draw_box(ax, 9.46, y_vit + 0.12, 0.92, 0.78, "Logits", "10 lớp",
             facecolor="#f4f4f4", edgecolor="#555555", title_size=9.2, sub_size=8.0)

    # Dashed DeiT distillation branch
    draw_box(ax, 7.96, 2.02, 2.42, 0.64, "E3 DeiT: Dist Head (192→10)",
             "Hard label từ Teacher ResNet-18 (10%)",
             facecolor="#fff3e0", edgecolor="#c76d00", linestyle="--", lw=1.2,
             title_size=8.8, sub_size=7.8)

    # Arrows for ViT
    draw_arrow(ax, 1.08, y_vit + h_vit / 2, 1.28, y_vit + h_vit / 2)
    draw_arrow(ax, 2.80, y_vit + h_vit / 2, 3.00, y_vit + h_vit / 2)
    draw_arrow(ax, 4.76, y_vit + h_vit / 2, 4.96, y_vit + h_vit / 2)
    draw_arrow(ax, 7.72, y_vit + 0.51, 7.96, y_vit + 0.51)
    draw_arrow(ax, 9.24, y_vit + 0.51, 9.46, y_vit + 0.51)
    draw_arrow(ax, 7.72, y_vit + 0.14, 7.96, 2.34, color="#c76d00", linestyle="--")

    # Separator line
    ax.plot([0.10, 10.38], [1.80, 1.80], color="#cccccc", linestyle=":", linewidth=1.0)

    # Panel (b): ResNet-18 CIFAR
    ax.text(0.10, 1.54, "(b) ResNet-18 điều chỉnh cho CIFAR (2,80M tham số) — tự cài đặt",
            fontsize=10.5, fontweight="bold", color="#2d6a4f", va="center")

    y_cnn = 0.24
    h_cnn = 0.98

    draw_box(ax, 0.10, y_cnn, 0.98, h_cnn, "Ảnh vào", "32×32×3",
             facecolor="#f4f4f4", edgecolor="#555555")
    draw_box(ax, 1.30, y_cnn, 1.46, h_cnn, "CIFAR Stem", "Conv 3×3, s=1\nBN+ReLU (no Pool)",
             facecolor="#e6f4ea", edgecolor="#2d6a4f")
    draw_box(ax, 2.98, y_cnn, 1.14, h_cnn, "Stage 1", "2× ResBlock\n32 ch, 32×32",
             facecolor="#d4edda", edgecolor="#2d6a4f")
    draw_box(ax, 4.34, y_cnn, 1.14, h_cnn, "Stage 2", "2× ResBlock\n64 ch, 16×16",
             facecolor="#d4edda", edgecolor="#2d6a4f")
    draw_box(ax, 5.70, y_cnn, 1.14, h_cnn, "Stage 3", "2× ResBlock\n128 ch, 8×8",
             facecolor="#d4edda", edgecolor="#2d6a4f")
    draw_box(ax, 7.06, y_cnn, 1.14, h_cnn, "Stage 4", "2× ResBlock\n256 ch, 4×4",
             facecolor="#d4edda", edgecolor="#2d6a4f")
    draw_box(ax, 8.42, y_cnn, 0.88, h_cnn, "GAP", "4×4→1×1\n256 dim",
             facecolor="#e6f4ea", edgecolor="#2d6a4f", title_size=9.2, sub_size=8.0)
    draw_box(ax, 9.50, y_cnn, 0.88, h_cnn, "Linear", "256→10\nLogits",
             facecolor="#f4f4f4", edgecolor="#555555", title_size=9.2, sub_size=8.0)

    # Arrows for ResNet-18
    for (x1, x2) in [(1.08, 1.30), (2.76, 2.98), (4.12, 4.34),
                     (5.48, 5.70), (6.84, 7.06), (8.20, 8.42), (9.30, 9.50)]:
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
