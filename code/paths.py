from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"
RESULTS_FREQ = RESULTS / "frequency"
RESULTS_COSTS = RESULTS / "costs"
RESULTS_DIFF = RESULTS / "differentiation"
RESULTS_IMPULSE = RESULTS / "impulse"

FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"


def freq_path(f):
    return RESULTS_FREQ / f"freq_f{f}.npz"


def costs_path(c1, c2):
    return RESULTS_COSTS / f"costs_c{c1:.2f}_c{c2:.2f}.npz"


def diff_path(mu):
    return RESULTS_DIFF / f"diff_mu{mu:.2f}.npz"
