"""
Impulse-response (deviation) test

After convergence, we force the slow firm (F2) to undercut the fast firm 
(F1) for one period and observe the trajectory of greedy play with frozen Q. 
This tests:
  - whether the equilibrium is sustained by an implicit punishment threat
    (does F1 retaliate by also dropping when F2 deviates?), and
  - how quickly the system returns to the converged leader-follower
    equilibrium after a single-period deviation.

Produces the data behind Figures 4, 5, 6 and 10 in results/impulse/.
Run as:
    python impulse_response.py
"""
import math
import time
from multiprocessing import cpu_count, get_context

import matplotlib.pyplot as plt
import numpy as np
from numba import njit

from fast_sim import build_payoffs, init_Q, warmup
from paths import RESULTS_IMPULSE
from plot_style import (
    COLOR_F1, COLOR_F2, COLOR_REF, LABEL_F1, LABEL_F2,
    apply_style, format_price_axis, save_both,
)


# Pre- and post-deviation horizons (in wall-clock ticks). Calvano (2020) uses
# ~25 post-deviation ticks; we use longer horizons here so the recovery phase
# is fully visible at higher f (where F2 decides every f ticks and the
# punishment phase scales accordingly). Per-f horizons: 40 at f=3, 80 at
# f=5, 120 at f=8.
PRE_HORIZON = 5
POST_HORIZON_BY_F = {3: 40, 5: 80, 8: 120}
DEFAULT_POST_HORIZON = 40

N_SIMS = 200
COSTS_FIG10 = (1.15, 1.0)


# Core numba routine: train to convergence + deviate + replay

@njit(cache=True, fastmath=True)
def _impulse_response_sim(Q, PI, frequency, alpha_f1, alpha_f2, beta,
                          delta_disc, tstable1, tstable2, tmax,
                          f1_explore_scale, pre_horizon, post_horizon,
                          dev_undercut_ticks, seed):
    """
    Returns:
      rec_a0, rec_a1: int arrays of length pre + 1 + post
      converged    : bool, True if training hit the stability threshold
    """
    np.random.seed(seed)
    k = PI.shape[0]
    s0 = 0
    s1 = 0
    stable0 = 0
    stable1 = 0
    prev_a1 = 0
    a0 = 0
    a1 = 0
    pi0 = 0.0
    pi1 = 0.0

    # --- training phase ---
    converged = False
    for t in range(tmax):
        pr_explore1 = np.exp(-(t / (frequency * f1_explore_scale)) * beta)
        pr_explore2 = np.exp(-(t / frequency) * beta)

        if pr_explore1 > np.random.random():
            a0 = np.random.randint(0, k)
        else:
            a0 = np.argmax(Q[0, s0, s1])

        if t % frequency == 0:
            if pr_explore2 > np.random.random():
                a1 = np.random.randint(0, k)
            else:
                a1 = np.argmax(Q[1, s0, s1])
        else:
            a1 = prev_a1
        prev_a1 = a1

        pi0 = PI[a0, a1, 0]
        pi1 = PI[a0, a1, 1]
        ns0 = a0
        ns1 = a1

        old0 = np.argmax(Q[0, s0, s1])
        max_n0 = np.max(Q[0, ns0, ns1])
        Q[0, s0, s1, a0] = (1 - alpha_f1) * Q[0, s0, s1, a0] + alpha_f1 * (pi0 + delta_disc * max_n0)
        new0 = np.argmax(Q[0, s0, s1])
        if old0 == new0:
            stable0 += 1
        else:
            stable0 = 0

        old1 = np.argmax(Q[1, s0, s1])
        max_n1 = np.max(Q[1, ns0, ns1])
        Q[1, s0, s1, a1] = (1 - alpha_f2) * Q[1, s0, s1, a1] + alpha_f2 * (pi1 + delta_disc * max_n1)
        new1 = np.argmax(Q[1, s0, s1])
        if old1 == new1:
            stable1 += 1
        else:
            stable1 = 0

        s0 = ns0
        s1 = ns1

        if stable0 > tstable1 and stable1 > tstable2:
            converged = True
            break

    n_total = pre_horizon + 1 + post_horizon
    rec_a0 = np.zeros(n_total, dtype=np.int64)
    rec_a1 = np.zeros(n_total, dtype=np.int64)

    if not converged:
        return rec_a0, rec_a1, False

    # impulse-response phase: greedy with frozen Q
    for i in range(pre_horizon):
        rel_t = i - pre_horizon  # negative
        a0 = np.argmax(Q[0, s0, s1])
        if rel_t % frequency == 0:
            a1 = np.argmax(Q[1, s0, s1])
        else:
            a1 = prev_a1
        prev_a1 = a1
        rec_a0[i] = a0
        rec_a1[i] = a1
        s0 = a0
        s1 = a1

    # Deviation tick: F1 greedy, F2 forced to undercut by `dev_undercut_ticks`
    a0 = np.argmax(Q[0, s0, s1])
    a1_dev = a0 - dev_undercut_ticks
    if a1_dev < 0:
        a1_dev = 0
    a1 = a1_dev
    prev_a1 = a1
    rec_a0[pre_horizon] = a0
    rec_a1[pre_horizon] = a1
    s0 = a0
    s1 = a1

    for i in range(post_horizon):
        rel_t = i + 1
        a0 = np.argmax(Q[0, s0, s1])
        if rel_t % frequency == 0:
            a1 = np.argmax(Q[1, s0, s1])
        else:
            a1 = prev_a1
        prev_a1 = a1
        rec_a0[pre_horizon + 1 + i] = a0
        rec_a1[pre_horizon + 1 + i] = a1
        s0 = a0
        s1 = a1

    return rec_a0, rec_a1, True


@njit(cache=True, fastmath=True)
def _impulse_response_warm():
    PI = np.zeros((3, 3, 2), dtype=np.float64)
    Q = np.zeros((2, 3, 3, 3), dtype=np.float64)
    _impulse_response_sim(Q, PI, 1, 0.15, 0.15, 4e-6, 0.95, 10, 20, 100,
                          1.0, 5, 10, 2, 0)


def _worker(args):
    (PI, frequency, alpha_f1, alpha_f2, beta, delta_disc, tstable1, tstable2,
     tmax, f1_explore_scale, pre_horizon, post_horizon,
     dev_undercut_ticks, seed) = args
    Q = init_Q(PI, delta_disc)
    return _impulse_response_sim(
        Q, PI, frequency, alpha_f1, alpha_f2, beta, delta_disc,
        tstable1, tstable2, tmax, f1_explore_scale,
        pre_horizon, post_horizon, dev_undercut_ticks, seed,
    )


def run_impulse(PI, frequency=3, n_sims=200, alpha=0.15, beta=4e-6,
                delta_disc=0.95, tstable1=int(1e5), tstable2=int(2e5),
                tmax=None, f1_explore_scale=None,
                pre_horizon=PRE_HORIZON, post_horizon=DEFAULT_POST_HORIZON,
                dev_undercut_ticks=2, base_seed=0):
    if f1_explore_scale is None:
        f1_explore_scale = math.sqrt(frequency)
    if tmax is None:
        # Same tmax as run_main_experiments.tmax_for_freq at f >= 3
        tmax = int(max(int(1e7), int(1e7 * frequency / 3)) * f1_explore_scale)

    tasks = [
        (PI, frequency, float(alpha), float(alpha), beta, delta_disc,
         int(tstable1), int(tstable2), int(tmax), float(f1_explore_scale),
         int(pre_horizon), int(post_horizon), int(dev_undercut_ticks),
         base_seed + i)
        for i in range(n_sims)
    ]
    ctx = get_context("spawn")
    n_workers = min(8, cpu_count())
    with ctx.Pool(n_workers) as pool:
        results = pool.map(_worker, tasks,
                           chunksize=max(1, n_sims // (n_workers * 4)))
    actions0 = np.array([r[0] for r in results], dtype=np.int64)
    actions1 = np.array([r[1] for r in results], dtype=np.int64)
    converged = np.array([r[2] for r in results], dtype=bool)
    return actions0, actions1, converged


# Plotting

def _plot_impulse(A, actions0, actions1, frequency, dev_ticks,
                  pre_horizon, post_horizon, p_comp, p_mono, savename):
    apply_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.0))

    prices0 = A[actions0]
    prices1 = A[actions1]
    t_axis = np.arange(-pre_horizon, 1 + post_horizon)

    mean_p0 = prices0.mean(axis=0)
    mean_p1 = prices1.mean(axis=0)

    ax.plot(t_axis, mean_p0, color=COLOR_F1, marker='o', markersize=4,
            linewidth=1.5, label=LABEL_F1)
    ax.plot(t_axis, mean_p1, color=COLOR_F2, marker='s', markersize=4,
            linewidth=1.5, label=LABEL_F2)

    ax.axvline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.6,
               label='F2 forced deviation (tick 0)')
    ax.axhline(p_comp, color=COLOR_REF, linestyle='--', linewidth=1.0,
               label='Bertrand')
    ax.axhline(p_mono, color=COLOR_REF, linestyle=':', linewidth=1.0,
               label='Monopoly')

    ax.set_xlabel('Decision Points')
    ax.set_ylabel('Price')
    ax.set_title(f'Deviation Response (f={frequency})')
    ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.03), fontsize=9,
              framealpha=0.95)
    format_price_axis(ax)
    save_both(fig, savename)
    plt.close(fig)


# Deviation-magnitude sweep at f = 3

def _plot_punishment_depth_summary(A, sweep_data, p_comp, p_mono,
                                   frequency, pre_horizon, savename):
    """
    Summary chart: how punishment depth scales with deviation magnitude.

    For each deviation level we report:
      - F2's deviation tick price (what F2 was forced to play at t=0)
      - F1's punishment trough (min of F1's mean trajectory across the
        post-deviation window)
      - The depth gap (F1's converged mean − F1's punishment trough)
    """
    apply_style()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    devs = sorted(sweep_data.keys())
    f1_pre_means = []
    f1_trough_means = []
    f2_dev_means = []
    for dev in devs:
        actions0, actions1 = sweep_data[dev]
        prices0 = A[actions0]
        prices1 = A[actions1]
        # F1's pre-deviation mean (average over the first pre_horizon periods)
        f1_pre_means.append(prices0[:, :pre_horizon].mean())
        # F1's punishment trough: trough of the cross-simulation mean
        # trajectory after the deviation.
        mean_traj_f1 = prices0.mean(axis=0)
        f1_trough_means.append(float(mean_traj_f1[pre_horizon + 1:].min()))
        # F2's deviation tick price (index pre_horizon)
        f2_dev_means.append(float(prices1[:, pre_horizon].mean()))

    devs_arr = np.array(devs)
    f1_trough_arr = np.array(f1_trough_means)
    f2_dev_arr = np.array(f2_dev_means)

    ax.plot(devs_arr, f1_trough_arr, color=COLOR_F1, marker='o',
            linewidth=1.6, label='F1 punishment trough (mean trajectory)')
    ax.plot(devs_arr, f2_dev_arr, color=COLOR_F2, marker='s',
            linestyle='--', linewidth=1.6,
            label='F2 deviation price (forced action at tick 0)')
    ax.axhline(f1_pre_means[0], color='black', linestyle=':',
               linewidth=1.0, label='F1 converged (pre-deviation) price')
    ax.axhline(p_comp, color=COLOR_REF, linestyle='--', linewidth=1.0,
               label='Bertrand–Nash')

    ax.set_xlabel('F2 deviation magnitude (grid ticks below F1 converged action)')
    ax.set_ylabel('Price')
    ax.set_title(f'Punishment depth vs deviation magnitude (f={frequency})')
    ax.set_xticks(devs_arr)
    ax.legend(loc='best', fontsize=8)
    format_price_axis(ax)
    save_both(fig, savename)
    plt.close(fig)


# Main

def _run_and_save(path, PI, A, frequency, dev, post_horizon, base_seed, **extra):
    t0 = time.time()
    actions0, actions1, converged = run_impulse(
        PI, frequency=frequency, n_sims=N_SIMS, dev_undercut_ticks=dev,
        post_horizon=post_horizon, base_seed=base_seed,
    )
    n_kept = int(converged.sum())
    print(f"  {path.name}: [{time.time() - t0:.1f}s] "
          f"{n_kept}/{len(converged)} converged")
    np.savez(
        path, A=A, frequency=frequency, dev_undercut_ticks=dev,
        pre_horizon=PRE_HORIZON, post_horizon=post_horizon,
        actions0=actions0[converged], actions1=actions1[converged], **extra,
    )


def main():
    print("Compiling JIT (one-time)...")
    t0 = time.time()
    warmup()
    _impulse_response_warm()
    print(f"  ready ({time.time() - t0:.1f}s)")
    RESULTS_IMPULSE.mkdir(parents=True, exist_ok=True)

    A, PI, _, _ = build_payoffs()

    # Figures 4 and 6: F2 undercuts by 2 grid ticks at f = 3 and f = 8.
    for f in (3, 8):
        _run_and_save(RESULTS_IMPULSE / f"impulse_f{f}.npz", PI, A,
                      frequency=f, dev=2, post_horizon=POST_HORIZON_BY_F[f],
                      base_seed=900_000 + f * 1000)

    # Figure 5: deviation-magnitude sweep at f = 3.
    for dev in (1, 2, 3, 4):
        _run_and_save(RESULTS_IMPULSE / f"deviation_sweep_f3_dev{dev}.npz",
                      PI, A, frequency=3, dev=dev, post_horizon=40,
                      base_seed=950_000 + dev)

    # Figure 10: F1 at a small cost disadvantage (c1 = 1.15, c2 = 1.0), f = 3.
    A_c, PI_c, _, _ = build_payoffs(c=COSTS_FIG10)
    _run_and_save(RESULTS_IMPULSE / "impulse_cost_c1.15_f3.npz", PI_c, A_c,
                  frequency=3, dev=2, post_horizon=40,
                  base_seed=940_000 + 115,
                  c1=COSTS_FIG10[0], c2=COSTS_FIG10[1])

    print("\nDone. Build the figures with: python make_figures.py")


if __name__ == "__main__":
    main()
