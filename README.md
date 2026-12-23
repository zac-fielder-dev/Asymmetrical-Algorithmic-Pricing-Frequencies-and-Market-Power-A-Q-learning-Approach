# Asymmetrical Algorithmic Pricing Frequencies and Market Power: A Q-learning Approach

Replication code and data for Fielder & Jamil, "Asymmetrical Algorithmic Pricing Frequencies and Market Power: A Q-learning Approach" - *Journal of Economic Behavior and Organization*.

Two Q-learning pricing algorithms compete in a logit-demand Bertrand market (following Calvano et al., 2020). Firm 1 can change its price every period, while Firm 2 can only change its price every *f* periods. The code simulates the learning process and stores the results. You can easily re-run this simulation and rebuild the tables using our scripts.

## Repository layout

```
code/
  fast_sim.py              Q-learning simulator
  impulse_response.py      deviation (impulse-response) experiments
  run_main_experiments.py  frequency, cost and differentiation experiments
  make_figures.py          Figures 3-11 from results/
  make_tables.py           Tables 1-3 from results/
  plot_style.py            figure styling helper
  paths.py                 folder locations
results/                   per-simulation outputs (.npz), one file per parameter cell
  frequency/               f = 1..8                    (Tables 1, Figures 7-8)
  costs/                   (c1, c2) cells at f = 3     (Table 2, Figure 9)
  differentiation/         mu = 0.1..0.5 at f = 3      (Table 3, Figure 11)
  impulse/                 deviation experiments       (Figures 4, 5, 6, 10)
figures/                   paper figures, PNG and PDF
tables/                    Tables 1-3 as CSV and Markdown
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code
python make_figures.py     # rebuild Figures 3-11 from the saved results
python make_tables.py      # rebuild Tables 1-3 from the saved results
```

To rerun the simulations themselves (this overwrites `results/`):

```bash
python run_main_experiments.py                    # all three (frequency, costs, differentiation)
python run_main_experiments.py frequency          # frequency
python run_main_experiments.py costs              # costs
python run_main_experiments.py differentiation    # differentiation
python impulse_response.py                        # Figures 4, 5, 6, 10
```

The simulations run in parallel on up to 8 cores. As a guide, on an Apple M2 Pro `run_main_experiments.py` took about 3 hours 10 minutes in total: about 1.5 hours for the frequency sweep, 1 hour for costs and 45 minutes for differentiation.

## Where each result comes from

| Paper | Data | Built by |
|---|---|---|
| Table 1, adoption-game payoffs | `results/frequency/freq_f1.npz`, `freq_f3.npz` | `make_tables.py` |
| Table 2 | `results/costs/costs_c1.00_c1.30.npz`, `c1.00_c1.00`, `c1.30_c1.00` | `make_tables.py` |
| Table 3 | `results/differentiation/diff_mu0.10` to `0.50` | `make_tables.py` |
| Figures 1-2 | timing diagrams | — |
| Figure 3 | exploration schedule (analytic) | `make_figures.py` |
| Figures 4, 6 | `results/impulse/impulse_f3.npz`, `impulse_f8.npz` | `make_figures.py` |
| Figure 5 | `results/impulse/deviation_sweep_f3_dev1` to `dev4` | `make_figures.py` |
| Figures 7a, 7b, 8 | `results/frequency/freq_f1` to `f8` | `make_figures.py` |
| Figure 9 | `results/costs/` (all seven cells) | `make_figures.py` |
| Figure 10 | `results/impulse/impulse_cost_c1.15_f3.npz` | `make_figures.py` |
| Figure 11 | `results/differentiation/` | `make_figures.py` |

## Model settings

- Logit demand: a = 2, a0 = 0, mu = 0.25 (baseline), marginal cost c = 1 (baseline).
- Q-learning: alpha = 0.15, delta = 0.95, beta = 4e-6, memory of one period, k = 15 prices spanning slightly beyond [Bertrand-Nash, monopoly].
- Exploration (paper eqs. 3-4): F2: eps(t) = exp(-beta t / f). F1: eps(t) = exp(-beta t / (f sqrt(f))). At f = 1 both reduce to Calvano et al. (2020).
- Convergence: each firm's greedy action unchanged for 1e5 (F1) and 2e5 (F2) consecutive periods. The run length tmax scales as f·sqrt(f), with a minimum of 1e7.
- Simulations per parameter cell: 5000 for the frequency, cost and differentiation experiments; 200 for the deviation (impulse-response) experiments.


## Reproducibility

Each simulation *i* in a cell uses the RNG seed `base_seed + i`, and every simulation starts from a fresh Q-matrix. The base seeds are fixed in `run_main_experiments.py` and `impulse_response.py`, so rerunning either script reproduces the saved files in `results/` exactly, and `make_figures.py` and `make_tables.py` then reproduce the paper's figures and tables. This was checked by rerunning samples of simulations from every experiment and comparing them with the stored files. The simulator is compiled with numba's `fastmath`, so on a different CPU or with different package versions (see `requirements.txt`) a rerun may give statistically equivalent rather than bit-identical results.
