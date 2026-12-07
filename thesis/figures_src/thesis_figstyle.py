"""Shared figure style for every thesis figure script.

Rules it implements (thesis/guidelines/thesis_writing_guidelines.md, Section 7):
  * figures are drawn at their final printed width, so fonts print at the size set here;
    include them in LaTeX at the same width (\\includegraphics[width=\\textwidth] for FULL,
    width=0.6\\textwidth for SIX_TENTHS, ...);
  * Times New Roman to match the thesis body (it also has Hebrew glyphs), STIX for math;
  * TrueType (Type 42) font embedding, never Type 3;
  * vector PDF, constrained layout, no bbox_inches="tight" (it changes the printed size);
  * Okabe-Ito colors, and ONE fixed color + marker per metric in every figure.

Usage:
    from thesis_figstyle import FULL, size, metric_style, save, OURS, NEUTRAL
    fig, ax = plt.subplots(figsize=size(FULL, ratio=0.5))
    ...
    save(fig, "ch06_part_auc.pdf")
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "thesis/overleaf/latex/content/images"

# ---- sizes: thesis is A4 with 3 cm margins -> \textwidth = 15 cm ----
CM = 1 / 2.54
FULL = 15.0 * CM            # 5.906 in, \textwidth
SIX_TENTHS = 0.6 * FULL     # for narrow single plots (width=0.6\textwidth)
HALF = 0.48 * FULL          # one panel of a two-panel subfigure row (width=0.48\textwidth)
GOLD = (5 ** 0.5 - 1) / 2


def size(width: float = FULL, ratio: float = GOLD) -> tuple[float, float]:
    """(width, height) in inches for a figure printed at `width`."""
    return (width, width * ratio)


# ---- Okabe-Ito palette (Wong 2011, Nature Methods 8:441) ----
BLUE, ORANGE, SKY, GREEN = "#0072B2", "#E69F00", "#56B4E9", "#009E73"
YELLOW, VERMILLION, PURPLE, BLACK = "#F0E442", "#D55E00", "#CC79A7", "#000000"
NEUTRAL, LIGHT, DARK = "#8C8C8C", "#C8C8C8", "#4D4D4D"
OURS = BLUE

# One fixed style per metric, looked up by name (never by plotting order).
_METRICS = {
    "MorphEvalHeb": (BLUE, "o"),
    "Jev": (ORANGE, "D"),
    "FactCG": (GREEN, "s"),
    "SummaC-ZS": (VERMILLION, "^"),
    "ENFS": (PURPLE, "v"),
    "FineSurE": (SKY, "P"),
    "ROUGE-2": (DARK, "x"),
    "ROUGE-L": (DARK, "+"),
    "BERTScore (AlephBERT)": (NEUTRAL, "h"),
    "BERTScore (heBERT)": (NEUTRAL, "h"),
}


def metric_style(name: str) -> dict:
    color, marker = _METRICS.get(name, (NEUTRAL, "."))
    return {"color": color, "marker": marker}


mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "mathtext.default": "regular",
    # thesis body is 12 pt and captions ~11 pt; 9-10 pt in figures is the practical floor
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 4.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "grid.linewidth": 0.4, "grid.color": "#E0E0E0",
    "axes.prop_cycle": mpl.cycler(color=[BLUE, ORANGE, GREEN, VERMILLION, PURPLE, SKY, DARK]),
    "hatch.linewidth": 0.6,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 400,            # only affects rasterized artists
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def save(fig, name: str, script: str | None = None) -> Path:
    """Save a vector PDF at the figure's own size, with provenance in the metadata."""
    import inspect
    script = script or Path(inspect.stack()[1].filename).name
    path = OUT / name
    fig.savefig(path, metadata={"Creator": f"{script}@{_git_sha()}",
                                "Title": Path(name).stem})
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))
    return path
