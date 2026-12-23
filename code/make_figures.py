"""
Run with:  python make_figures.py
Output:    figures/figNN_*.{png,pdf}
"""

import math
import numpy as np
import matplotlib.pyplot as plt

from fast_sim import build_payoffs
from impulse_response import (
    _plot_impulse, _plot_punishment_depth_summary, PRE_HORIZON,
)
from paths import RESULTS_IMPULSE, costs_path, diff_path, freq_path
from plot_style import (
    apply_style, firm_kwargs, reference_line, integer_xticks, save_both,
    format_price_axis, format_profit_axis,
    COLOR_F1, COLOR_F2, COLOR_REF, LABEL_F1, LABEL_F2, MARKER_F1, MARKER_F2,
)

BETA = 4e-6
FREQS = list(range(1, 9))


def _load_freq(f):
    d = np.load(freq_path(f))
    return {
        "p_comp": float(d["p_comp"].mean()),
        "p_mono": float(d["p_mono"].mean()),
        "p1":     d["A"][d["actions0"]],
        "p2":     d["A"][d["actions1"]],
        "pi1":    d["profits0"],
        "pi2":    d["profits1"],
        "a0":     d["actions0"],
        "a1":     d["actions1"],
    }


def _profit_at(p, a=2.0, a0=0.0, mu=0.25, c=1.0):
    """Per-firm profit at price vector p under the default demand parameters."""
    e = np.exp((a - p) / mu)
    d = e / (np.sum(e) + np.exp(a0 / mu))
    return (p - c) * d


# Figure 3: exploration decay at f = 3

def fig03_exploration_decay():
    f = 3

    def epsilon(t, scale):
        """eps(t) = exp(-(t / (f * scale)) * beta)."""
        return np.exp(-(t / (f * scale)) * BETA)

    # ~4 half-lives of F1's schedule, so the curves reach eps < 0.02.
    t = np.linspace(0, 3_500_000, 800)
    t_million = t / 1e6

    fig, ax = plt.subplots()
    ax.plot(t_million, epsilon(t, math.sqrt(f)), color=COLOR_F1,
            linewidth=2.0, label=LABEL_F1)
    ax.plot(t_million, epsilon(t, 1.0), color=COLOR_F2,
            linewidth=2.0, label=LABEL_F2)
    ax.set_xlabel('Decision Points (millions)')
    ax.set_ylabel(r'Exploration probability $\varepsilon(t)$')
    ax.set_title(r'Exploration decay at $f=3$: F1 scale = $\sqrt{f}$, F2 scale = 1')
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc='upper right')
    fig.tight_layout()
    save_both(fig, 'fig03_exploration_decay')
    plt.close(fig)


# Figures 4, 5, 6, 10: deviation (impulse) responses

def _impulse_figure(npz_name, savename, costs=(1.0, 1.0)):
    data = np.load(RESULTS_IMPULSE / npz_name)
    _, _, p_comp, p_mono = build_payoffs(c=costs)
    _plot_impulse(
        data["A"], data["actions0"], data["actions1"],
        frequency=int(data["frequency"]),
        dev_ticks=int(data["dev_undercut_ticks"]),
        pre_horizon=int(data["pre_horizon"]),
        post_horizon=int(data["post_horizon"]),
        p_comp=float(p_comp.mean()), p_mono=float(p_mono.mean()),
        savename=savename,
    )


def fig04_deviation_response_f3():
    _impulse_figure("impulse_f3.npz", 'fig04_deviation_response_f3')


def fig05_punishment_depth_f3():
    A, _, p_comp, p_mono = build_payoffs()
    sweep_data = {}
    for dev in (1, 2, 3, 4):
        d = np.load(RESULTS_IMPULSE / f"deviation_sweep_f3_dev{dev}.npz")
        sweep_data[dev] = (d["actions0"], d["actions1"])
    _plot_punishment_depth_summary(
        A, sweep_data, float(p_comp.mean()), float(p_mono.mean()),
        frequency=3, pre_horizon=PRE_HORIZON,
        savename='fig05_punishment_depth_f3',
    )


def fig06_deviation_response_f8():
    _impulse_figure("impulse_f8.npz", 'fig06_deviation_response_f8')


def fig10_deviation_response_cost_f3():
    _impulse_figure("impulse_cost_c1.15_f3.npz",
                    'fig10_deviation_response_cost_c1.15_f3', costs=(1.15, 1.0))


# Figure 7: price (a) and profit (b) by frequency

def _band_panel(ax, data, key, label_firm, color, marker):
    x = np.array(FREQS)
    means = np.array([d[key].mean() for d in data])
    qs = np.array([np.percentile(d[key], [10, 25, 50, 75, 90]) for d in data])
    ax.fill_between(x, qs[:, 0], qs[:, 4], color=color, alpha=0.12, linewidth=0,
                    label=f'{label_firm}: 10-90%')
    ax.fill_between(x, qs[:, 1], qs[:, 3], color=color, alpha=0.28, linewidth=0,
                    label=f'{label_firm}: IQR (25-75%)')
    ax.plot(x, means, color=color, marker=marker, linewidth=1.5,
            label=f'{label_firm}: mean')


def fig07a_price_by_frequency():
    data = [_load_freq(f) for f in FREQS]
    fig, ax = plt.subplots()
    _band_panel(ax, data, 'p1', LABEL_F1, COLOR_F1, MARKER_F1)
    _band_panel(ax, data, 'p2', LABEL_F2, COLOR_F2, MARKER_F2)
    reference_line(ax, data[0]["p_comp"], 'Bertrand', style='--')
    reference_line(ax, data[0]["p_mono"], 'Monopoly', style=':')
    ax.set_xlabel('Frequency (F1 updates per F2 update)')
    ax.set_ylabel('Converged price')
    ax.set_title('Mean price by frequency with cross-sim dispersion bands')
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.04), fontsize=8, ncol=2)
    integer_xticks(ax)
    format_price_axis(ax)
    save_both(fig, 'fig07a_price_by_frequency')
    plt.close(fig)


def fig07b_profit_by_frequency():
    _, _, p_comp, p_mono = build_payoffs()
    pi_N = float(_profit_at(p_comp).mean())
    pi_M = float(_profit_at(p_mono).mean())

    avg_pi1, se_pi1, avg_pi2, se_pi2 = [], [], [], []
    for f in FREQS:
        d = _load_freq(f)
        n = len(d["pi1"])
        avg_pi1.append(float(d["pi1"].mean()))
        se_pi1.append(float(d["pi1"].std(ddof=1) / np.sqrt(n)))
        avg_pi2.append(float(d["pi2"].mean()))
        se_pi2.append(float(d["pi2"].std(ddof=1) / np.sqrt(n)))

    x = np.array(FREQS)
    fig, ax = plt.subplots()
    ax.errorbar(x, avg_pi1, yerr=se_pi1, **firm_kwargs(1))
    ax.errorbar(x, avg_pi2, yerr=se_pi2, **firm_kwargs(2))
    reference_line(ax, pi_N, 'Bertrand', style='--')
    reference_line(ax, pi_M, 'Monopoly', style=':')
    ax.set_xlabel('Frequency (F1 updates per F2 update)')
    ax.set_ylabel('Average Profit')
    ax.set_title('Average profit vs. frequency asymmetry')
    ax.legend(loc='best')
    format_profit_axis(ax)
    integer_xticks(ax)
    save_both(fig, 'fig07b_profit_by_frequency')
    plt.close(fig)


# Figure 8: share of simulations with F1 pricing below / at-or-below F2

def fig08_undercut_share():
    strict, weak = [], []
    for f in FREQS:
        d = _load_freq(f)
        lt = float((d["a0"] < d["a1"]).mean())
        eq = float((d["a0"] == d["a1"]).mean())
        strict.append(lt)
        weak.append(lt + eq)

    fig, ax = plt.subplots()
    ax.plot(FREQS, weak, marker=MARKER_F2, color=COLOR_F2,
            linewidth=1.8, markersize=6, linestyle='--',
            label=r'$p_{F1} \leq p_{F2}$')
    ax.plot(FREQS, strict, marker=MARKER_F1, color=COLOR_F1,
            linewidth=1.8, markersize=6,
            label=r'$p_{F1} < p_{F2}$')
    reference_line(ax, 0.5, 'Equal split (50%)', style='--')
    ax.set_xlabel('Frequency (F1 updates per F2 update)')
    ax.set_ylabel('Proportion of simulations')
    ax.set_title('Proportion of F1 pricing at or below F2 across frequencies')
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc='best')
    integer_xticks(ax)
    save_both(fig, 'fig08_undercut_share')
    plt.close(fig)


# Figure 9: converged prices by cost asymmetry (f = 3)

COST_POINTS = [(-0.50, (1.00, 1.50)), (-0.30, (1.00, 1.30)),
               (-0.15, (1.00, 1.15)), (0.00, (1.00, 1.00)),
               (+0.15, (1.15, 1.00)), (+0.30, (1.30, 1.00)),
               (+0.50, (1.50, 1.00))]


def fig09_price_by_cost_asymmetry():
    cells = []
    for _, (c1, c2) in COST_POINTS:
        A, _, p_comp, p_mono = build_payoffs(c=(c1, c2))
        d = np.load(costs_path(c1, c2))
        p0 = A[d["actions0"]]; p1 = A[d["actions1"]]
        n = len(p0)
        cells.append({
            "p1_mean": p0.mean(), "p1_se": p0.std(ddof=1) / np.sqrt(n),
            "p2_mean": p1.mean(), "p2_se": p1.std(ddof=1) / np.sqrt(n),
            "p_comp": float(p_comp.mean()), "p_mono": float(p_mono.mean()),
        })
    delta = np.array([dc for dc, _ in COST_POINTS])
    p1 = np.array([c["p1_mean"] for c in cells])
    p1_se = np.array([c["p1_se"] for c in cells])
    p2 = np.array([c["p2_mean"] for c in cells])
    p2_se = np.array([c["p2_se"] for c in cells])

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.errorbar(delta, p1, yerr=p1_se, color=COLOR_F1, marker=MARKER_F1,
                markersize=7, linewidth=1.8, capsize=3, label=LABEL_F1)
    ax.errorbar(delta, p2, yerr=p2_se, color=COLOR_F2, marker=MARKER_F2,
                markersize=7, linewidth=1.8, capsize=3, label=LABEL_F2)

    # Shading for the "F1 undercuts F2" section.
    ax.axvspan(delta.min() - 0.05, 0.225, color=COLOR_F1, alpha=0.05, linewidth=0)
    ax.axvspan(0.225, delta.max() + 0.05, color=COLOR_F2, alpha=0.05, linewidth=0)
    ax.text(-0.45, 1.71, 'F1 undercuts F2', color=COLOR_F1, fontsize=9,
            ha='left', va='bottom', alpha=0.85)
    ax.text(+0.46, 1.71, 'F1 above F2', color=COLOR_F2, fontsize=9,
            ha='right', va='bottom', alpha=0.85)
    ax.axvline(0, color='black', linestyle='-', linewidth=0.6, alpha=0.35)

    # Bertrand and monopoly references at equal costs.
    bertrand_equal = cells[3]["p_comp"]
    monopoly_equal = cells[3]["p_mono"]
    ax.axhline(bertrand_equal, color=COLOR_REF, linestyle='--', linewidth=1.0,
               label=f'Bertrand (equal-cost = {bertrand_equal:.3f})')
    ax.axhline(monopoly_equal, color=COLOR_REF, linestyle=':', linewidth=1.0,
               label=f'Monopoly (equal-cost = {monopoly_equal:.3f})')

    ax.set_xlabel(r'Cost asymmetry $\Delta c = c_1 - c_2$')
    ax.set_ylabel('Converged price (mean ± SE)')
    ax.set_title(r'Converged prices by cost asymmetry ($f=3$, high cost up to 1.5)')
    ax.set_xticks(delta)
    ax.set_xticklabels([f'{dc:+.2f}' if dc != 0 else '0' for dc in delta])
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.12), fontsize=9)
    format_price_axis(ax)
    ax.set_ylim(min(p1.min(), p2.min(), bertrand_equal) - 0.06,
                max(p1.max(), p2.max(), monopoly_equal) + 0.06)
    fig.tight_layout()
    save_both(fig, 'fig09_price_by_cost_asymmetry')
    plt.close(fig)


# Figure 11: price (a) and profit (b) by horizontal differentiation

def fig11_differentiation():
    mus = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    rows = []
    for mu in mus:
        A, _, _, _ = build_payoffs(mu=mu)
        d = np.load(diff_path(mu))
        n = len(d["actions0"])
        rows.append([(x.mean(), x.std(ddof=1) / np.sqrt(n)) for x in
                     (A[d["actions0"]], A[d["actions1"]],
                      d["profits0"], d["profits1"])])
    (p1m, p1e), (p2m, p2e), (pi1m, pi1e), (pi2m, pi2e) = (
        np.array([r[i] for r in rows]).T for i in range(4))

    fig, (axp, axpi) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    axp.errorbar(mus, p1m, yerr=p1e, **firm_kwargs(1))
    axp.errorbar(mus, p2m, yerr=p2e, **firm_kwargs(2))
    axp.set_ylabel('Average Price')
    axp.set_title(r'(a) Price vs. $\mu$')
    axp.legend(loc='best')
    format_price_axis(axp)
    axpi.errorbar(mus, pi1m, yerr=pi1e, **firm_kwargs(1))
    axpi.errorbar(mus, pi2m, yerr=pi2e, **firm_kwargs(2))
    axpi.set_xlabel(r'$\mu$ (horizontal differentiation)')
    axpi.set_ylabel('Average Profit')
    axpi.set_title(r'(b) Profit vs. $\mu$')
    axpi.legend(loc='best')
    format_profit_axis(axpi)
    fig.tight_layout()
    save_both(fig, 'fig11_differentiation')
    plt.close(fig)


FIGURES = [
    fig03_exploration_decay,
    fig04_deviation_response_f3,
    fig05_punishment_depth_f3,
    fig06_deviation_response_f8,
    fig07a_price_by_frequency,
    fig07b_profit_by_frequency,
    fig08_undercut_share,
    fig09_price_by_cost_asymmetry,
    fig10_deviation_response_cost_f3,
    fig11_differentiation,
]


if __name__ == "__main__":
    apply_style()
    for make in FIGURES:
        make()
        print(f"wrote {make.__name__}")
