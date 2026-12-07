"""Shared matplotlib style for the ACL paper's charts (guidelines #P042-#P049).

Mirrors thesis/figures_src/thesis_figstyle.py, at ACL sizes. Keep METRIC_STYLE identical
in both files, so each metric has the same color and marker in the paper and the thesis.

  * ACL A4: column 7.7 cm (COL), text width 16 cm (TEXT). Build at the printed width and
    include with \\includegraphics[width=\\columnwidth] / [width=\\textwidth].
  * Times New Roman (ACL body font; it also has Hebrew), STIX math, 8 pt text, 7.5 pt ticks.
  * Vector PDF with TrueType (Type 42) fonts, constrained layout, no bbox_inches="tight".
  * Okabe-Ito colors; never color alone.
"""
from __future__ import annotations

import inspect
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
EVAL = REPO / "paper/results/eval"
FIGURES = REPO / "paper/overleaf/figures"     # \graphicspath of acl_latex.tex
PREVIEW = Path(__file__).resolve().parent / "out"

CM = 1 / 2.54
COL = 7.7 * CM      # 3.03 in
TEXT = 16.0 * CM    # 6.30 in

BLUE, ORANGE, SKY, GREEN = "#0072B2", "#E69F00", "#56B4E9", "#009E73"
YELLOW, VERMILLION, PURPLE, BLACK = "#F0E442", "#D55E00", "#CC79A7", "#000000"
NEUTRAL, LIGHT, DARK = "#8C8C8C", "#C8C8C8", "#4D4D4D"

METRIC_STYLE = {
    "MorphEvalHeb": (BLUE, "o"),
    "Jev": (ORANGE, "D"),
    "FactCG": (GREEN, "s"),
    "SummaC-ZS": (VERMILLION, "^"),
    "ENFS": (PURPLE, "v"),
    "FineSurE": (SKY, "P"),
}


def metric_style(name: str) -> dict:
    color, marker = METRIC_STYLE.get(name, (NEUTRAL, "o"))
    return {"color": color, "marker": marker}


mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "mathtext.default": "regular",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "legend.frameon": False, "legend.handlelength": 1.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 4,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "grid.linewidth": 0.4, "grid.color": "#E3E3E3",
    "hatch.linewidth": 0.5,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
    "savefig.dpi": 400,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def save(fig, name: str, folder: Path = FIGURES) -> Path:
    """Write the PDF at the figure's own size (+ a PNG preview in charts/out/)."""
    script = Path(inspect.stack()[1].filename).name
    path = folder / f"{name}.pdf"
    fig.savefig(path, metadata={"Creator": f"{script}@{_git_sha()}", "Title": name})
    PREVIEW.mkdir(exist_ok=True)
    fig.savefig(PREVIEW / f"{name}_preview.png", dpi=220)
    plt.close(fig)
    print("wrote", path.relative_to(REPO))
    return path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)
