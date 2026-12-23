"""
Run with:  python make_tables.py
Output:    tables/tableN_*.{csv,md}

Rebuilds Tables 1-3 from the saved results/. Each cell reports the mean
across simulations with the standard deviations.
"""

import csv
import numpy as np

from fast_sim import build_payoffs
from paths import TABLES, costs_path, diff_path, freq_path

TABLE2_CELLS = [(1.0, 1.3), (1.0, 1.0), (1.3, 1.0)]
TABLE3_MUS = [0.1, 0.2, 0.3, 0.4, 0.5]


def _cell_stats(d, A):
    """Mean and SD of each firm's converged price and profit, plus shares."""
    p1, p2 = A[d["actions0"]], A[d["actions1"]]
    return {
        "n":      len(p1),
        "price":  [(x.mean(), x.std(ddof=1)) for x in (p1, p2)],
        "profit": [(x.mean(), x.std(ddof=1))
                   for x in (d["profits0"], d["profits1"])],
        "conv":   d["converged"].mean(),
        "lt":     (d["actions0"] < d["actions1"]).mean(),
        "le":     (d["actions0"] <= d["actions1"]).mean(),
    }


def _ms(x, dp=3):
    """'mean (sd)' with the mean to `dp` decimals and the SD to 3."""
    return f"{x[0]:.{dp}f} ({x[1]:.3f})"


def _pct(x):
    return f"{x:.0%}"


def _write(name, title, header, rows, n_sims):
    """Save as CSV and Markdown, and print to terminal."""
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"{name}.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([header] + rows)

    note = (f"Note: standard deviations across simulations in brackets; "
            f"{n_sims} simulations per cell.")
    md = [f"**{title}**", "",
          "| " + " | ".join(header) + " |",
          "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", note, ""]
    (TABLES / f"{name}.md").write_text("\n".join(md))

    widths = [max(len(str(r[i])) for r in [header] + rows)
              for i in range(len(header))]
    print(f"\n{title}")
    for r in [header] + rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths, strict=True)))
    print(note)


def _n_label(cells):
    ns = sorted({c["n"] for c in cells})
    return str(ns[0]) if len(ns) == 1 else "/".join(map(str, ns))


# Table 1: symmetric (f = 1) vs asymmetric (f = 3) frequencies

def table1():
    A = build_payoffs()[0]
    sym = _cell_stats(np.load(freq_path(1)), A)
    asym = _cell_stats(np.load(freq_path(3)), A)
    header = ["", "Symmetric: Firm 1", "Symmetric: Firm 2",
              "Asymmetric: Firm 1", "Asymmetric: Firm 2"]
    rows = [
        ["Average Price"] + [_ms(s["price"][i]) for s in (sym, asym)
                             for i in (0, 1)],
        ["Average Profit"] + [_ms(s["profit"][i]) for s in (sym, asym)
                              for i in (0, 1)],
        ["Convergence Rate", _pct(sym["conv"]), "", _pct(asym["conv"]), ""],
        ["Share with pF1 < pF2", _pct(sym["lt"]), "", _pct(asym["lt"]), ""],
        ["Share with pF1 <= pF2", _pct(sym["le"]), "", _pct(asym["le"]), ""],
    ]
    _write("table1_frequency", "Table 1: Prices and Profits under Symmetric "
           "and Asymmetric Frequencies", header, rows, _n_label([sym, asym]))


# Table 2: asymmetric marginal costs at f = 3

def table2():
    header = ["(C1, C2)", "Price: Firm 1", "Price: Firm 2",
              "Profit: Firm 1", "Profit: Firm 2"]
    rows, cells = [], []
    for c1, c2 in TABLE2_CELLS:
        A = build_payoffs(c=(c1, c2))[0]
        s = _cell_stats(np.load(costs_path(c1, c2)), A)
        cells.append(s)
        rows.append([f"({c1:.1f}, {c2:.1f})",
                     _ms(s["price"][0]), _ms(s["price"][1]),
                     _ms(s["profit"][0]), _ms(s["profit"][1])])
    _write("table2_costs", "Table 2: Prices and Profits with Asymmetric Costs",
           header, rows, _n_label(cells))


# Table 3: horizontal differentiation at f = 3

def table3():
    header = ["", "Price: Firm 1", "Price: Firm 2",
              "Profit: Firm 1", "Profit: Firm 2"]
    rows, cells = [], []
    for mu in TABLE3_MUS:
        A = build_payoffs(mu=mu)[0]
        s = _cell_stats(np.load(diff_path(mu)), A)
        cells.append(s)
        rows.append([f"mu = {mu:.1f}",
                     _ms(s["price"][0], 2), _ms(s["price"][1], 2),
                     _ms(s["profit"][0], 2), _ms(s["profit"][1], 2)])
    _write("table3_differentiation", "Table 3: Impact of Increasing "
           "Horizontal Differentiation", header, rows, _n_label(cells))


TABLES_ALL = [table1, table2, table3]


if __name__ == "__main__":
    for make in TABLES_ALL:
        make()
    print(f"\nwrote {TABLES}")
