"""Shared figure style for every phase, so all figures use the same colors and sizes."""
import matplotlib as mpl

# Identity colors: each entity keeps its color in every figure.
GROUP_COLORS = {"Control": "#2a78d6", "AD": "#eb6834"}   # blue, orange
SEX_COLORS = {"F": "#1baf7a", "M": "#6250d6"}            # aqua, violet
COHORT_COLORS = {False: "#898781", True: "#008300"}      # new subject (gray), also in GSE95587 (green)
COHORT_LABELS = {False: "New in GSE125583", True: "Also in GSE95587"}
SET_COLORS = {"MitoCarta3.0": "#1baf7a", "KEGG_OXPHOS": "#6250d6", "KEGG_Glycolysis": "#e87ba4"}

# Magnitude: one hue, light -> dark.
SEQUENTIAL_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
HIGHLIGHT = "#0b0b0b"  # ring/label for flagged samples

SINGLE_COL = (5, 4)     # inches
DOUBLE_COL = (10, 4.5)
DPI = 200


def apply():
    """Set matplotlib defaults: recessive axes and grid, readable text."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "text.color": INK,
        "legend.frameon": False,
        "lines.linewidth": 2,
    })
