"""Figures for thesis Chapter 2 (Preliminaries).

ch02_tokenization.pdf : subword tokens per whitespace word, from docs/experiments.md
                         Exp. 2 (NeoDictaBERT, all 4,024 benchmark summaries),
                         Exp. 5 (entity spans vs. rest of sentence, n=2,875 summaries),
                         Exp. 9 (FactCG SentencePiece tokenizer, 300 source articles).
ch02_crossencoder.pdf  : schematic of the cross-encoder used by all MorphEvalHeb
                         classifiers (NeoDictaBERT config.json + modeling_neobert.py).
Run: ~/.cache/morphevalheb_env/bin/python thesis/figures_src/ch02_figures.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "overleaf" / "latex" / "content" / "images"
RED, GRAY, LIGHT = "#C0392B", "#7F7F7F", "#D9D9D9"
plt.rcParams.update({"font.family": "serif", "font.size": 10})


def tokenization():
    labels = [
        "NeoDictaBERT\nentity spans",
        "NeoDictaBERT\nrest of sentence",
        "NeoDictaBERT\nall summaries",
        "FactCG (DeBERTa-v3)\nsource articles",
    ]
    vals = [1.00, 1.24, 1.275, 4.30]  # Exp. 5, Exp. 5, Exp. 2, Exp. 9
    colors = [RED, RED, RED, GRAY]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1], height=0.6)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 0.05, b.get_y() + b.get_height() / 2, f"{v:g}", va="center")
    ax.axvline(1.0, color="black", lw=0.6, ls=":")
    ax.set_xlabel("Subword tokens per whitespace-delimited Hebrew word")
    ax.set_xlim(0, 4.9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "ch02_tokenization.pdf")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc, ec="black", fs=9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight=weight)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", lw=0.9))


def crossencoder():
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    # input tokens
    toks = [("[CLS]", "#F5B7B1"), ("article (premise)", LIGHT), ("[SEP]", "white"),
            ("summary or claim (hypothesis)", LIGHT), ("[SEP]", "white")]
    widths = [0.9, 3.4, 0.8, 3.6, 0.8]
    x = 0.25
    for (t, c), w in zip(toks, widths):
        box(ax, x, 0.2, w, 0.6, t, c, fs=8)
        x += w + 0.05
    arrow(ax, 5, 0.85, 5, 1.35)
    box(ax, 0.25, 1.4, 9.55, 1.5,
        "NeoDictaBERT encoder: 28 transformer layers, hidden size 768\n"
        "full self-attention across both texts (max 4,096 tokens)",
        "#FDEDEC", ec=RED, fs=9)
    arrow(ax, 0.7, 2.95, 0.7, 3.4)
    box(ax, 0.25, 3.45, 2.2, 0.55, "[CLS] vector (768)", "#F5B7B1", fs=8)
    arrow(ax, 2.5, 3.72, 2.8, 3.72)
    box(ax, 2.85, 3.45, 4.0, 0.55, "dropout · dense 768→768 · tanh · dropout", "white", fs=7.5)
    arrow(ax, 6.9, 3.72, 7.15, 3.72)
    box(ax, 7.2, 3.45, 2.6, 0.55, "linear 768→K (logits)", "white", fs=8)
    arrow(ax, 8.0, 4.05, 6.9, 4.75)
    arrow(ax, 8.8, 4.05, 9.0, 4.75)
    box(ax, 4.1, 4.8, 3.4, 1.1,
        "binary verifier (K=2)\nsoftmax → P(faithful)\ncross-entropy loss", "white", fs=8)
    box(ax, 7.6, 4.8, 2.2, 1.1,
        "multi-label (K≈20)\nsigmoid per family\nweighted BCE", "white", fs=8)
    fig.tight_layout()
    fig.savefig(OUT / "ch02_crossencoder.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tokenization()
    crossencoder()
    print("written to", OUT)
