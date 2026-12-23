"""
Figure styling.
"""

from typing import Any

import matplotlib as mpl
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from paths import FIGURES


# Tableau-10 palette — colour-blind friendly, journal-standard.
COLOR_F1  = '#1f77b4'   # blue, fast firm
COLOR_F2  = '#d62728'   # red, slow firm
COLOR_REF = '#7f7f7f'   # neutral grey for reference lines (Bertrand, monopoly, 50%)

LABEL_F1 = 'Firm 1 (fast)'
LABEL_F2 = 'Firm 2 (slow)'

MARKER_F1 = 'o'
MARKER_F2 = 's'


def apply_style():
    """Set a clean publication-quality matplotlib style. Call once per script."""
    mpl.rcParams.update({
        # figure / saving
        'figure.figsize':       (7.0, 4.5),
        'figure.dpi':           100,
        'savefig.dpi':          300,
        'savefig.bbox':         'tight',
        'pdf.fonttype':         42,        # embed TrueType
        'ps.fonttype':          42,
        # typography
        'font.family':          'sans-serif',
        'font.sans-serif':      ['Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size':            11,
        'axes.labelsize':       11,
        'axes.titlesize':       11,
        'xtick.labelsize':      10,
        'ytick.labelsize':      10,
        'legend.fontsize':      10,
        # axes / spines
        'axes.linewidth':       0.8,
        'axes.spines.top':      False,
        'axes.spines.right':    False,
        'axes.axisbelow':       True,     # grid drawn behind data
        # grid
        'axes.grid':            True,
        'grid.linewidth':       0.4,
        'grid.alpha':           0.6,
        'grid.color':           '#cccccc',
        # ticks
        'xtick.direction':      'out',
        'ytick.direction':      'out',
        # lines & markers
        'lines.linewidth':      1.5,
        'lines.markersize':     5,
        'errorbar.capsize':     3,
        # legend
        'legend.frameon':       False,
        'legend.borderaxespad': 0.5,
    })


def firm_kwargs(firm) -> dict[str, Any]:
    """Return consistent matplotlib kwargs for the given firm (1 or 2).
    Used as `ax.errorbar(..., **firm_kwargs(1))` to keep colour + marker +
    label aligned across every figure in the paper."""
    if firm == 1:
        return dict(color=COLOR_F1, marker=MARKER_F1, label=LABEL_F1)
    return dict(color=COLOR_F2, marker=MARKER_F2, label=LABEL_F2)


def reference_line(ax, y, label, style='--'):
    """Horizontal reference line in the standard grey + style."""
    ax.axhline(y, linestyle=style, color=COLOR_REF, linewidth=1.0, label=label)


def format_price_axis(ax, decimals=2):
    """Restrict y-axis to `decimals` digits."""
    ax.yaxis.set_major_formatter(FormatStrFormatter(f'%.{decimals}f'))


def format_profit_axis(ax, decimals=2):
    ax.yaxis.set_major_formatter(FormatStrFormatter(f'%.{decimals}f'))


def integer_xticks(ax):
    """Force x-axis to show only integers (used for frequency)."""
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def save_both(fig, basename):
    """Write `figures/<basename>.png` and `figures/<basename>.pdf`"""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f'{basename}.png')
    fig.savefig(FIGURES / f'{basename}.pdf')
