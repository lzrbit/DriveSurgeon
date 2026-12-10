"""Shared figure style: Arial everywhere, flat colours, thin lines (IEEE two-column sizes)."""
import matplotlib as mpl
from matplotlib import font_manager as fm

# NPG-style palette : navy = ours, teal = success, coral = failure, amber = highlight / other variants
BLUE, ORANGE, GREEN, RED = "#3C5488", "#E39B3B", "#00A087", "#E64B35"
DARK, MID, LIGHT = "#2B2F36", "#8491B4", "#EEF1F5"
CYAN = "#4DBBD5"
ORIG = "#A3A9B2"  # the original (unedited) policy: neutral gray, apart from navy = ours 
ORIG_D = "#6F7782"  # the same gray, darker, for text and pills on white
COL_W, TEXT_W = 3.5, 7.16  # inches: IEEEtran column width and text width


def use():
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial Italic.ttf"):
        try:
            fm.fontManager.addfont(f)
        except Exception:
            pass
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 6.5, "axes.labelsize": 6.5, "axes.titlesize": 6.5,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2.0, "lines.linewidth": 0.9,
        "lines.solid_capstyle": "round", "patch.linewidth": 0.5, "hatch.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": DARK,
        "text.color": DARK, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    })


def letter(fig, x, y, s, **kw):
    """Panel letter (kept for old scripts): bold lowercase, 8 pt."""
    fig.text(x, y, s, fontsize=8, fontweight="bold", ha="left", va="top", color=DARK, **kw)


def sublabel(fig, x, y, s, **kw):
    """Sub-figure label under a panel, centred: '(a) Title'."""
    fig.text(x, y, s, fontsize=7, ha="center", va="top", color=DARK, **kw)


def label(ax, x, y, s, color, **kw):
    """Direct label next to a line (instead of a legend)."""
    kw.setdefault("fontsize", 6); ax.text(x, y, s, color=color, va="center", **kw)
