"""One style for every figure (Training Guide §15, §18). Version: v1.

Okabe-Ito colour-blind-safe palette; one fixed colour and marker per system.
"""
import matplotlib as mpl

__version__ = "v2"

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

SYSTEM_STYLE = {
    "transformer_scratch": {"color": "#D55E00", "marker": "s", "label": "Transformer (scratch)"},
    "bart_base": {"color": "#0072B2", "marker": "o", "label": "BART-base (fine-tuned)"},
    "llm_fewshot": {"color": "#009E73", "marker": "^", "label": "Qwen2.5-1.5B (8-shot)"},
}
SET_LABEL = {"aslg_test": "ASLG-PC12 test", "everyday_test": "Everyday test"}
SINGLE_COL_IN = 3.25
FULL_WIDTH_IN = 6.875
