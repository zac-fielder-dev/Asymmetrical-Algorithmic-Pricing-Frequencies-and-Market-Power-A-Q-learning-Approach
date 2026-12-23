"""
Main simulation experiments, driven by fast_sim.run_simulations

  Section 4.1-4.2: frequency sweep f = 1..8           -> results/frequency/
  Section 4.3:     asymmetric marginal costs (f = 3)  -> results/costs/
  Section 4.4:     horizontal differentiation (f = 3) -> results/differentiation/

Run with:  python run_main_experiments.py [frequency|costs|differentiation]
(no argument runs all three).
"""

import math
import sys
import time
import numpy as np

from fast_sim import build_payoffs, run_simulations, summarise, warmup
from paths import costs_path, diff_path, freq_path

N_SIMS_FREQ = 5000
N_SIMS_OTHER = 5000

FREQUENCIES = list(range(1, 9))
COST_CELLS = [(1.00, 1.50), (1.00, 1.30), (1.00, 1.15), (1.00, 1.00),
              (1.15, 1.00), (1.30, 1.00), (1.50, 1.00)]
MU_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5]


def f1_explore_scale(f):
    return math.sqrt(f)


def tmax_for_freq(f, base=int(1e7)):
    """
    tmax that gives F1 (the slower-decaying firm) time to reach a terminal
    exploration probability of ~1.6e-6 at every f
    """
    return max(base, int(base * f * f1_explore_scale(f) / 3))


def _report(label, A, res, seconds):
    s = summarise(A, res)
    print(f"  {label:18s} [{seconds:5.0f}s]  "
          f"p1={s['price1'][0]:.3f}  p2={s['price2'][0]:.3f}  "
          f"pi1={s['profit1'][0]:.3f}  pi2={s['profit2'][0]:.3f}  "
          f"conv={s['conv_rate']:.0%}  f1<f2={s['f1_undercuts_frac']:.0%}")


def _run_cell(PI, f, n_sims, base_seed):
    tmax = tmax_for_freq(f)
    scale = f1_explore_scale(f)
    res = run_simulations(PI, frequency=f, n_sims=n_sims, base_seed=base_seed,
                          tmax=tmax, f1_explore_scale=scale)
    return res, dict(frequency=f, tmax=tmax, f1_explore_scale=scale)


def frequency_sweep():
    print("\n=== Frequency sweep, f = 1..8 (Tables 1, Figures 7-8) ===")
    A, PI, p_comp, p_mono = build_payoffs()
    freq_path(1).parent.mkdir(parents=True, exist_ok=True)
    for f in FREQUENCIES:
        t0 = time.time()
        res, meta = _run_cell(PI, f, N_SIMS_FREQ, base_seed=1000 + f)
        np.savez(freq_path(f), A=A, p_comp=p_comp, p_mono=p_mono, **meta, **res)
        _report(f"f={f}", A, res, time.time() - t0)


def asymmetric_costs():
    print("\n=== Asymmetric costs, f = 3 (Table 2, Figure 9) ===")
    costs_path(1.0, 1.0).parent.mkdir(parents=True, exist_ok=True)
    for c1, c2 in COST_CELLS:
        A, PI, _, _ = build_payoffs(c=(c1, c2))
        t0 = time.time()
        seed = 2_000_000 + int(round(c1 * 100)) * 1000 + int(round(c2 * 100))
        res, meta = _run_cell(PI, 3, N_SIMS_OTHER, base_seed=seed)
        np.savez(costs_path(c1, c2), A=A, c1=c1, c2=c2, **meta, **res)
        _report(f"c=({c1:.2f},{c2:.2f})", A, res, time.time() - t0)


def differentiation():
    print("\n=== Horizontal differentiation, f = 3 (Table 3, Figure 11) ===")
    diff_path(0.1).parent.mkdir(parents=True, exist_ok=True)
    for mu in MU_VALUES:
        A, PI, _, _ = build_payoffs(mu=mu)
        t0 = time.time()
        res, meta = _run_cell(PI, 3, N_SIMS_OTHER, base_seed=int(mu * 1_000_000))
        np.savez(diff_path(mu), A=A, mu=mu, **meta, **res)
        _report(f"mu={mu:.2f}", A, res, time.time() - t0)


EXPERIMENTS = {
    "frequency": frequency_sweep,
    "costs": asymmetric_costs,
    "differentiation": differentiation,
}


if __name__ == "__main__":
    chosen = sys.argv[1:] or list(EXPERIMENTS)
    print("Compiling JIT (one-time)...")
    warmup()
    for name in chosen:
        EXPERIMENTS[name]()
    print("\nDone. Next: python make_figures.py")
