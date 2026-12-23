"""
Fast Q-learning simulation (we improved this approach following the 
requirement by the referree to increase the simulation count).

  - Q is reset for every simulation (each sim is now an independent run)
  - The inner loop is numba-jitted (~20-50x single-thread speedup)
  - Simulations run in parallel across processes (one per CPU core)
  - Per-sim RNG seeding for reproducibility
  - Returns per-sim arrays, enabling SE/CI and
    convergence-rate reporting downstream

Imported by run_main_experiments.py and impulse_response.py.
"""

import numpy as np
from multiprocessing import get_context, cpu_count
from scipy.optimize import fsolve
from numba import njit

# Default number of simulations per parameter cell.
N_SIMS = 5000


# One-time payoff construction (slow path, runs once per parameter cell)

def build_payoffs(n=2, c=(1.0, 1.0), a=2.0, a0=0.0, mu=0.25, k=15,
                  fairness=0.0):
    """
    Builds the discrete price grid A (k,) and the payoff tensor PI of
    shape (k, k, n) where PI[i, j, firm] is firm`s per-period payoff
    when F1 plays A[i] and F2 plays A[j].

    Supports asymmetric costs (pass c=(c1, c2)), product differentiation
    (mu), and Fehr-Schmidt inequity aversion (fairness > 0) - which we
    ended up omitting from the paper, but it is still very interesting and
    may serve useful for future research.

    Returns (A, PI, p_competitive, p_monopoly).
    """
    c_arr = np.asarray(c, dtype=np.float64)
    if c_arr.size == 1:
        c_arr = np.full(n, c_arr.item())

    def demand(p):
        e = np.exp((a - p) / mu)
        return e / (np.sum(e) + np.exp(a0 / mu))

    def foc(p):
        d = demand(p)
        return 1 - (p - c_arr) * (1 - d) / mu

    def foc_monopoly(p):
        d = demand(p)
        d_flip = np.flip(d)
        p_flip = np.flip(p)
        c_flip = np.flip(c_arr)
        return 1 - (p - c_arr) * (1 - d) / mu + (p_flip - c_flip) * d_flip / mu

    p0 = np.ones(n) * 3 * c_arr.mean()
    p_competitive = np.asarray(fsolve(foc, p0))
    p_monopoly = np.asarray(fsolve(foc_monopoly, p0))

    inner = np.linspace(p_competitive.min(), p_monopoly.max(), k - 2)
    delta = inner[1] - inner[0]
    A = np.linspace(inner.min() - delta, inner.max() + delta, k)

    PI = np.zeros((k, k, n), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            p = np.array([A[i], A[j]])
            d = demand(p)
            base = (p - c_arr) * d
            if fairness != 0.0:
                PI[i, j, 0] = base[0] - fairness * (base[1] - base[0])
                PI[i, j, 1] = base[1] - fairness * (base[0] - base[1])
            else:
                PI[i, j] = base

    return A, PI, p_competitive, p_monopoly


def init_Q(PI, delta_disc=0.95):
    """
    Q-table initialisation matching Calvano et al. (2020):
    Q[n, s0, s1, a] = mean_over_rival(PI[:, :, n]) / (1 - delta).

    Shape: (n, k, k, k).
    """
    k = PI.shape[0]
    n = PI.shape[2]
    Q = np.zeros((n, k, k, k), dtype=np.float64)
    for nn in range(n):
        pi_mean = np.mean(PI[:, :, nn], axis=1 - nn)
        Q[nn] = np.tile(pi_mean, (k, k, 1)) / (1 - delta_disc)
    return Q


# Hot loop: numba-jitted single simulation

@njit(cache=True, fastmath=True)
def _simulate_one(Q, PI, frequency, alpha_f1, alpha_f2, beta, delta_disc,
                  tstable1, tstable2, tmax, f1_explore_scale, seed):
    """
    One full Q-learning simulation. Q is modified in place (workers
    receive a fresh copy via init_Q). Returns the final actions, final
    per-period profits, convergence tick, and a converged flag.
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

    for t in range(tmax):

        pr_explore1 = np.exp(-(t / (frequency * f1_explore_scale)) * beta)
        pr_explore2 = np.exp(-(t / frequency) * beta)

        # Firm 1 acts every period
        if pr_explore1 > np.random.random():
            a0 = np.random.randint(0, k)
        else:
            a0 = np.argmax(Q[0, s0, s1])

        # Firm 2 acts every `frequency`-th period; else holds its last action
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

        # Q-update for firm 1, plus argmax-stability counter
        old_argmax0 = np.argmax(Q[0, s0, s1])
        max_next0 = np.max(Q[0, ns0, ns1])
        Q[0, s0, s1, a0] = (1 - alpha_f1) * Q[0, s0, s1, a0] + alpha_f1 * (pi0 + delta_disc * max_next0)
        new_argmax0 = np.argmax(Q[0, s0, s1])
        if old_argmax0 == new_argmax0:
            stable0 += 1
        else:
            stable0 = 0

        # Q-update for firm 2
        old_argmax1 = np.argmax(Q[1, s0, s1])
        max_next1 = np.max(Q[1, ns0, ns1])
        Q[1, s0, s1, a1] = (1 - alpha_f2) * Q[1, s0, s1, a1] + alpha_f2 * (pi1 + delta_disc * max_next1)
        new_argmax1 = np.argmax(Q[1, s0, s1])
        if old_argmax1 == new_argmax1:
            stable1 += 1
        else:
            stable1 = 0

        s0 = ns0
        s1 = ns1

        if stable0 > tstable1 and stable1 > tstable2:
            return a0, a1, pi0, pi1, t, True

    return a0, a1, pi0, pi1, tmax, False


# Trigger JIT compilation in the parent so the on-disk cache is warm before
# we spawn workers. Each spawned process will then pick up the cached binary
# rather than recompiling.
def warmup():
    PI = np.zeros((3, 3, 2), dtype=np.float64)
    Q = np.zeros((2, 3, 3, 3), dtype=np.float64)
    _simulate_one(Q, PI, 1, 0.15, 0.15, 4e-6, 0.95, 10, 20, 100, 1.0, 0)


# Multiprocessing harness

def _worker(args):
    (PI, frequency, alpha_f1, alpha_f2, beta, delta_disc,
     tstable1, tstable2, tmax, f1_explore_scale, seed) = args
    Q = init_Q(PI, delta_disc)
    return _simulate_one(Q, PI, frequency, alpha_f1, alpha_f2, beta, delta_disc,
                         tstable1, tstable2, tmax, f1_explore_scale, seed)


def run_simulations(PI, frequency=1, n_sims=N_SIMS, n_workers=None,
                    alpha=0.15, alpha_f1=None, beta=4e-6, delta_disc=0.95,
                    tstable1=int(1e5), tstable2=int(2e5), tmax=int(1e7),
                    f1_explore_scale=1.0, base_seed=0):
    """
    Run `n_sims` independent simulations in parallel.

    Per-simulation RNG seed = base_seed + i, so results are reproducible
    given the same (n_sims, base_seed) pair.

    Returns a dict of length-n_sims arrays:
        actions0, actions1    integer price indices (look up A[idx] for prices)
        profits0, profits1    per-period profits at the final tick
        t_converged           tick index at which the sim converged (or tmax)
        converged             bool, True if stability thresholds were hit
    """
    if n_workers is None:
        n_workers = min(8, cpu_count())

    a_f1 = float(alpha if alpha_f1 is None else alpha_f1)
    a_f2 = float(alpha)

    tasks = [
        (PI, frequency, a_f1, a_f2, beta, delta_disc,
         int(tstable1), int(tstable2), int(tmax),
         float(f1_explore_scale), base_seed + i)
        for i in range(n_sims)
    ]

    ctx = get_context("spawn")
    with ctx.Pool(n_workers) as pool:
        results = pool.map(_worker, tasks, chunksize=max(1, n_sims // (n_workers * 4)))

    return {
        "actions0":    np.array([r[0] for r in results], dtype=np.int64),
        "actions1":    np.array([r[1] for r in results], dtype=np.int64),
        "profits0":    np.array([r[2] for r in results], dtype=np.float64),
        "profits1":    np.array([r[3] for r in results], dtype=np.float64),
        "t_converged": np.array([r[4] for r in results], dtype=np.int64),
        "converged":   np.array([r[5] for r in results], dtype=bool),
    }


# Summary helpers

def summarise(A, res):
    """
    Convert per-sim arrays into mean + standard error for prices and
    profits, plus the fraction of sims that converged. Standard errors
    are computed over the n_sims independent runs.
    """
    p0 = A[res["actions0"]]
    p1 = A[res["actions1"]]
    n = len(p0)

    def m_se(x):
        return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))

    return {
        "price1":  m_se(p0),
        "price2":  m_se(p1),
        "profit1": m_se(res["profits0"]),
        "profit2": m_se(res["profits1"]),
        "conv_rate": float(res["converged"].mean()),
        "n_sims": n,
        "f1_undercuts_frac": float((res["actions0"] < res["actions1"]).mean()),
    }
