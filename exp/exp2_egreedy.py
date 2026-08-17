"""
exp2_egreedy.py  –  Epsilon-Greedy single-breakpoint lower-bound replication (Experiment 2)

Two hard instances:

Instance 1: "K rounds of arm-0-best, then arm-1-best"  (breakpoint at round K)
  Rounds 0..K-1  : arm 0 pays 1, all others pay 0
  Rounds K..T-1  : arm 1 pays 1, all others pay 0
  tau = 1-based post-break index of first arm-1 pull
  tau ~ Geometric(epsilon/K)  =>  E[tau] = K/epsilon

Instance 2: "persistent arm-0, then arm-1 beats arm-0"  (breakpoint at T//2)
  Rounds 0..T//2-1 : arm 0 pays 0.5, all others pay 0
  Rounds T//2..T-1 : arm 0 pays 0.5, arm 1 pays 1, all others pay 0
  B = pulls of arm 1 in first half  ~ Binomial(T//2, epsilon/K) approx.
  tau = 1-based post-break index of first round when xhat_arm0(t) <= xhat_arm1(t)
  Crossing condition simplifies to y(t_rel) >= B (since mean_arm0 == 0.5 exactly)

Case split (for domination):
  epsilon <= 4K/T  →  Instance 1 dominates (large tau, large regret)
  epsilon >  4K/T  →  Instance 2 dominates (large B, slow convergence)
Worst-case surrogate: max(mean_regret_inst1, mean_regret_inst2) should be >= T/8.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import product
from scipy import stats as scipy_stats

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Optional src imports (graceful fallback)
# ---------------------------------------------------------------------------

try:
    from src.environment import make_egreedy_instance1, make_egreedy_instance2
    from src.algorithms import EpsilonGreedyPolicy
    from src.simulator import run_simulation, mc_summary
    _USE_SRC = True
except Exception:
    _USE_SRC = False

# ---------------------------------------------------------------------------
# Parameter grids
# ---------------------------------------------------------------------------

K_VALUES       = [2, 3, 5]
T_VALUES       = [200, 400, 800]         # must be even
EPSILON_VALUES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
N_MC           = 2000

# ---------------------------------------------------------------------------
# Core simulation (standalone – no src imports)
# ---------------------------------------------------------------------------

def simulate_egreedy(
    K: int,
    T: int,
    epsilon: float,
    rewards: np.ndarray,
    seed: int,
    warm_start: bool = False,
    track_means: bool = False,
) -> dict:
    """Run one epsilon-greedy episode.

    Parameters
    ----------
    K          : number of arms
    T          : total rounds
    epsilon    : exploration probability  (0 <= epsilon <= 1)
    rewards    : (T, K) float array of per-round per-arm payoffs
    seed       : RNG seed
    warm_start : if True pull each arm once before the main loop
    track_means: if True record empirical mean for each arm at each round

    Returns
    -------
    dict with keys:
        arm_sequence, reward_sequence, regret_per_round,
        cumulative_regret, total_regret, counts, emp_means_final,
        [emp_means_trajectory]  (only when track_means=True)
    """
    rng = np.random.default_rng(seed)

    counts  = np.zeros(K, dtype=float)
    cum_rwd = np.zeros(K, dtype=float)
    arm_seq = np.empty(T, dtype=int)
    rwd_seq = np.empty(T, dtype=float)
    t_start = 0

    if warm_start:
        for k in range(min(K, T)):
            arm_seq[k] = k
            r = rewards[k, k]
            rwd_seq[k] = r
            counts[k]  += 1.0
            cum_rwd[k] += r
        t_start = min(K, T)

    if track_means:
        means_traj = np.zeros((T, K), dtype=float)

    for t in range(t_start, T):
        if rng.random() < epsilon:
            arm = int(rng.integers(0, K))
        else:
            safe_c    = np.maximum(counts, 1.0)
            emp_means = np.where(counts > 0, cum_rwd / safe_c, 0.0)
            max_val   = emp_means.max()
            best      = np.flatnonzero(emp_means == max_val)
            arm       = int(rng.choice(best))

        r = rewards[t, arm]
        arm_seq[t]  = arm
        rwd_seq[t]  = r
        counts[arm]   += 1.0
        cum_rwd[arm]  += r

        if track_means:
            safe_c = np.maximum(counts, 1.0)
            means_traj[t] = np.where(counts > 0, cum_rwd / safe_c, 0.0)

    oracle  = rewards.max(axis=1)
    reg_rnd = oracle - rwd_seq
    cum_reg = np.cumsum(reg_rnd)

    result = {
        "arm_sequence":      arm_seq,
        "reward_sequence":   rwd_seq,
        "regret_per_round":  reg_rnd,
        "cumulative_regret": cum_reg,
        "total_regret":      float(cum_reg[-1]) if T > 0 else 0.0,
        "counts":            counts,
        "emp_means_final":   np.where(counts > 0, cum_rwd / np.maximum(counts, 1.0), 0.0),
    }
    if track_means:
        result["emp_means_trajectory"] = means_traj
    return result


def _simulate_egreedy_batch(
    K: int,
    T: int,
    epsilon: float,
    rewards: np.ndarray,
    N_MC: int,
    seed: int,
) -> np.ndarray:
    """Vectorised batch epsilon-greedy: run N_MC replications in parallel.

    Returns
    -------
    arm_seqs : (N_MC, T) int array of arm choices
    rwd_seqs : (N_MC, T) float array of rewards received
    """
    rng      = np.random.default_rng(seed)
    counts   = np.zeros((N_MC, K), dtype=float)
    cum_rwd  = np.zeros((N_MC, K), dtype=float)
    arm_seqs = np.empty((N_MC, T), dtype=np.int32)
    rwd_seqs = np.empty((N_MC, T), dtype=float)
    row_idx  = np.arange(N_MC)

    for t in range(T):
        # Exploration flag: shape (N_MC,)
        explore = rng.random(N_MC) < epsilon

        # Greedy: add tiny uniform noise for tiebreaking
        safe_c    = np.maximum(counts, 1.0)
        emp_means = np.where(counts > 0, cum_rwd / safe_c, 0.0)  # (N_MC, K)
        emp_means += rng.random((N_MC, K)) * 1e-10
        greedy_arms = emp_means.argmax(axis=1)                    # (N_MC,)

        # Exploration: uniform random
        random_arms = rng.integers(0, K, size=N_MC)               # (N_MC,)

        arms = np.where(explore, random_arms, greedy_arms)        # (N_MC,)

        # Rewards for chosen arms
        rwds = rewards[t, arms]                                    # (N_MC,)

        # Update state
        counts[row_idx, arms]  += 1.0
        cum_rwd[row_idx, arms] += rwds

        arm_seqs[:, t] = arms
        rwd_seqs[:, t] = rwds

    return arm_seqs, rwd_seqs


# ---------------------------------------------------------------------------
# Instance reward builders (standalone)
# ---------------------------------------------------------------------------

def _build_rewards_inst1(K: int, T: int) -> np.ndarray:
    """Instance 1: arm 0 best for first K rounds, arm 1 best for rounds K..T-1."""
    rewards = np.zeros((T, K), dtype=float)
    rewards[:K, 0]  = 1.0   # first K rounds: arm 0 optimal
    rewards[K:,  1] = 1.0   # remaining T-K rounds: arm 1 optimal
    return rewards


def _build_rewards_inst2(K: int, T: int) -> np.ndarray:
    """Instance 2: arm 0 pays 0.5 always; arm 1 pays 1 in second half."""
    rewards = np.zeros((T, K), dtype=float)
    bp = T // 2
    rewards[:, 0]   = 0.5
    rewards[bp:, 1] = 1.0
    return rewards


def _get_rewards_inst1(K: int, T: int) -> np.ndarray:
    if _USE_SRC:
        try:
            return make_egreedy_instance1(K, T)
        except Exception:
            pass
    return _build_rewards_inst1(K, T)


def _get_rewards_inst2(K: int, T: int) -> np.ndarray:
    if _USE_SRC:
        try:
            return make_egreedy_instance2(K, T)
        except Exception:
            pass
    return _build_rewards_inst2(K, T)


# ---------------------------------------------------------------------------
# Instance 1  –  Monte Carlo
# ---------------------------------------------------------------------------

def run_instance1_mc(
    K: int,
    T: int,
    epsilon: float,
    N_MC: int = 2000,
    seed: int = 0,
) -> dict:
    """Monte Carlo for Instance 1 (vectorised over replications).

    Breakpoint at round K: arm 0 pays 1 for rounds 0..K-1,
    arm 1 pays 1 for rounds K..T-1.
    tau = 1-based post-break index of first arm-1 pull  ~ Geometric(epsilon/K).

    Returns summary dict with mean/std of tau and regret, plus raw arrays.
    """
    rewards = _get_rewards_inst1(K, T)
    bp = K   # breakpoint: first K rounds arm-0-best, then arm-1-best

    arm_seqs, rwd_seqs = _simulate_egreedy_batch(K, T, epsilon, rewards, N_MC, seed)

    # Regret
    oracle  = rewards.max(axis=1)                          # (T,)
    regrets = (oracle[None, :] - rwd_seqs).sum(axis=1)    # (N_MC,)

    # tau: 1-based post-break index of first arm-1 pull (arm 1 = index 1)
    post_arm1 = (arm_seqs[:, bp:] == 1)                   # (N_MC, T-bp)
    has_arm1  = post_arm1.any(axis=1)                      # (N_MC,)
    first_arm1 = post_arm1.argmax(axis=1)                  # (N_MC,)
    taus = np.where(has_arm1, first_arm1 + 1, T - bp + 1).astype(float)

    # Geometric distribution reference
    p = epsilon / K
    geom_mean = 1.0 / p if p > 0 else float("inf")
    threshold = 4.0 * K / T

    return {
        "K": K, "T": T, "epsilon": epsilon,
        "instance": 1,
        "mean_tau":           float(np.mean(taus)),
        "std_tau":            float(np.std(taus)),
        "median_tau":         float(np.median(taus)),
        "geometric_mean_tau": geom_mean,
        "tau_ratio": float(np.mean(taus)) / geom_mean if np.isfinite(geom_mean) else np.nan,
        "mean_regret":    float(np.mean(regrets)),
        "std_regret":     float(np.std(regrets)),
        "threshold_4KT":  threshold,
        "inst1_dominates": epsilon <= threshold,
        "taus":    taus,
        "regrets": regrets,
    }


# ---------------------------------------------------------------------------
# Instance 2  –  Monte Carlo
# ---------------------------------------------------------------------------

def run_instance2_mc(
    K: int,
    T: int,
    epsilon: float,
    N_MC: int = 2000,
    seed: int = 0,
) -> dict:
    """Monte Carlo for Instance 2 (vectorised over replications).

    For Instance 2 arm 0 pays exactly 0.5 in every round, so
    mean_arm0(t) == 0.5 whenever arm 0 has been pulled.
    The crossing condition mean_arm0 <= mean_arm1 simplifies to
    y(t_rel) >= B  (where y = post-break arm-1 pulls, B = pre-break arm-1 pulls),
    allowing a fully vectorised tau computation.

    Returns summary dict with mean/std of B, tau, regret, plus raw arrays.
    """
    rewards = _get_rewards_inst2(K, T)
    bp = T // 2

    arm_seqs, rwd_seqs = _simulate_egreedy_batch(K, T, epsilon, rewards, N_MC, seed)

    # Regret
    oracle  = rewards.max(axis=1)                          # (T,)
    regrets = (oracle[None, :] - rwd_seqs).sum(axis=1)    # (N_MC,)

    # B: pre-break arm-1 pulls
    B_arr = (arm_seqs[:, :bp] == 1).sum(axis=1).astype(float)  # (N_MC,)

    # y(t_rel): cumulative post-break arm-1 pulls after each post-break round
    post_arm1 = (arm_seqs[:, bp:] == 1)                   # (N_MC, T-bp)
    y = np.cumsum(post_arm1, axis=1)                       # (N_MC, T-bp)

    # Crossing: y > 0 AND y >= B  (exact because mean_arm0 == 0.5 always)
    crossed = (y > 0) & (y >= B_arr[:, None])              # (N_MC, T-bp)
    has_cross  = crossed.any(axis=1)                       # (N_MC,)
    first_cross = crossed.argmax(axis=1)                   # (N_MC,)
    taus = np.where(has_cross, first_cross + 1, T - bp + 1).astype(float)

    # Binomial reference for B
    p = epsilon / K
    binom_mean = bp * p
    binom_std  = np.sqrt(bp * p * (1.0 - p))
    threshold  = 4.0 * K / T
    crossing_ratio = float(np.mean(taus)) / float(np.mean(B_arr) + 1e-9)

    return {
        "K": K, "T": T, "epsilon": epsilon,
        "instance": 2,
        "mean_B":        float(np.mean(B_arr)),
        "std_B":         float(np.std(B_arr)),
        "binom_mean_B":  binom_mean,
        "binom_std_B":   binom_std,
        "mean_tau":      float(np.mean(taus)),
        "std_tau":       float(np.std(taus)),
        "crossing_ratio": crossing_ratio,
        "mean_regret":   float(np.mean(regrets)),
        "std_regret":    float(np.std(regrets)),
        "threshold_4KT": threshold,
        "inst2_dominates": epsilon > threshold,
        "B_arr":  B_arr,
        "taus":   taus,
        "regrets": regrets,
    }


# ---------------------------------------------------------------------------
# Full sweep
# ---------------------------------------------------------------------------

def run_sweep(N_MC: int = N_MC) -> pd.DataFrame:
    rows = []
    total = len(K_VALUES) * len(T_VALUES) * len(EPSILON_VALUES)
    done  = 0

    for K, T, eps in product(K_VALUES, T_VALUES, EPSILON_VALUES):
        done += 1
        print(f"  [{done:3d}/{total}] K={K} T={T:4d} eps={eps:.3f} …", end=" ", flush=True)

        r1 = run_instance1_mc(K, T, eps, N_MC=N_MC, seed=0)
        r2 = run_instance2_mc(K, T, eps, N_MC=N_MC, seed=1000)

        worst_regret   = max(r1["mean_regret"], r2["mean_regret"])
        dominant_inst  = 1 if r1["mean_regret"] >= r2["mean_regret"] else 2
        t8_bound       = T / 8
        # admissible: T >= 16K (ensures both instances give T/8 lower bound)
        admissible     = (T >= 16 * K)
        exceeds_bound  = worst_regret >= t8_bound if admissible else None
        threshold      = 4.0 * K / T

        rows.append({
            "K": K, "T": T, "epsilon": eps,
            "threshold_4KT":      threshold,
            "inst1_dominates_expected": eps <= threshold,
            "inst2_dominates_expected": eps > threshold,
            "dominant_inst_actual":     dominant_inst,
            "case_split_correct":       (
                (eps <= threshold and dominant_inst == 1) or
                (eps > threshold  and dominant_inst == 2)
            ),
            # Instance 1 stats
            "i1_mean_tau":         r1["mean_tau"],
            "i1_std_tau":          r1["std_tau"],
            "i1_geom_mean_tau":    r1["geometric_mean_tau"],
            "i1_tau_ratio":        r1["tau_ratio"],
            "i1_mean_regret":      r1["mean_regret"],
            "i1_std_regret":       r1["std_regret"],
            # Instance 2 stats
            "i2_mean_B":           r2["mean_B"],
            "i2_binom_mean_B":     r2["binom_mean_B"],
            "i2_mean_tau":         r2["mean_tau"],
            "i2_crossing_ratio":   r2["crossing_ratio"],
            "i2_mean_regret":      r2["mean_regret"],
            "i2_std_regret":       r2["std_regret"],
            # Worst-case
            "worst_regret":    worst_regret,
            "T_over_8":        t8_bound,
            "admissible":      admissible,
            "exceeds_T8":      exceeds_bound,
        })

        print(f"regret I1={r1['mean_regret']:.1f}  I2={r2['mean_regret']:.1f}  "
              f"worst={worst_regret:.1f}  T/8={t8_bound:.1f}")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_regret_vs_epsilon(df: pd.DataFrame) -> None:
    """Mean regret vs epsilon for both instances, with T/8 line."""
    n_K = len(K_VALUES)
    n_T = len(T_VALUES)
    fig, axes = plt.subplots(n_K, n_T, figsize=(5 * n_T, 4 * n_K), squeeze=False)

    for ki, K in enumerate(K_VALUES):
        for ti, T in enumerate(T_VALUES):
            ax  = axes[ki][ti]
            sub = df[(df.K == K) & (df["T"] == T)].sort_values("epsilon")
            if sub.empty:
                continue

            ax.semilogx(sub["epsilon"], sub["i1_mean_regret"], "b-o",
                        markersize=4, linewidth=1.5, label="Instance 1")
            ax.semilogx(sub["epsilon"], sub["i2_mean_regret"], "r-s",
                        markersize=4, linewidth=1.5, label="Instance 2")
            ax.semilogx(sub["epsilon"], sub["worst_regret"],   "k--",
                        linewidth=1.2, label="Worst-case")
            ax.axhline(T / 8, color="green", linestyle=":", linewidth=1.2,
                       label=f"T/8={T/8:.0f}")
            # mark case-split threshold
            thr = 4.0 * K / T
            ax.axvline(thr, color="purple", linestyle="--", linewidth=0.8,
                       label=f"4K/T={thr:.4f}")
            ax.set_title(f"K={K}, T={T}", fontsize=9)
            ax.set_xlabel("epsilon")
            ax.set_ylabel("Mean regret")
            ax.legend(fontsize=6)
            ax.grid(alpha=0.3)

    fig.suptitle("ε-Greedy: Mean Regret vs ε (Both Instances)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp2_regret_vs_epsilon.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_tau_distributions(df: pd.DataFrame) -> None:
    """Histograms of tau for Instance 1 and Instance 2 (vectorised)."""
    K_plot   = 2
    T_plot   = 400
    eps_list = [0.01, 0.05, 0.2]
    ncols    = len(eps_list)

    fig, axes = plt.subplots(2, ncols, figsize=(5 * ncols, 8))

    for col, eps in enumerate(eps_list):
        # --- Instance 1 -------------------------------------------------
        r1    = run_instance1_mc(K_plot, T_plot, eps, N_MC=N_MC, seed=0)
        taus1 = r1["taus"]
        p1    = eps / K_plot
        geom_x   = np.arange(1, min(int(taus1.max()) + 2, 500))
        geom_pmf = (1 - p1) ** (geom_x - 1) * p1

        ax1 = axes[0][col]
        ax1.hist(taus1, bins=min(60, int(taus1.max()) + 1),
                 density=True, alpha=0.65, color="steelblue", label="Empirical τ")
        if p1 > 0:
            ax1.plot(geom_x, geom_pmf, "r-", linewidth=1.5,
                     label=f"Geom(ε/K={p1:.4f})")
        ax1.set_title(f"Instance 1  ε={eps}", fontsize=9)
        ax1.set_xlabel("τ (post-break rounds until arm 1 first pulled)")
        ax1.set_ylabel("Density")
        ax1.legend(fontsize=7)
        ax1.grid(alpha=0.3)

        # --- Instance 2 -------------------------------------------------
        r2    = run_instance2_mc(K_plot, T_plot, eps, N_MC=N_MC, seed=1000)
        taus2 = r2["taus"]
        B_arr = r2["B_arr"]

        ax2 = axes[1][col]
        ax2.hist(taus2, bins=50, density=True, alpha=0.65, color="salmon",
                 label="Empirical τ")
        ax2.axvline(np.mean(B_arr), color="navy", linewidth=1.5, linestyle="--",
                    label=f"E[B]={np.mean(B_arr):.1f}")
        ax2.axvline(np.mean(taus2), color="darkred", linewidth=1.5, linestyle=":",
                    label=f"E[τ]={np.mean(taus2):.1f}")
        ax2.set_title(f"Instance 2  ε={eps}", fontsize=9)
        ax2.set_xlabel("τ (post-break rounds until xhat_0 ≤ xhat_1)")
        ax2.set_ylabel("Density")
        ax2.legend(fontsize=7)
        ax2.grid(alpha=0.3)

    fig.suptitle(f"ε-Greedy: τ Distributions  (K={K_plot}, T={T_plot}, N={N_MC})",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp2_tau_dist.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_mean_trajectories() -> None:
    """Empirical mean trajectories for a representative single run."""
    K, T, eps = 2, 400, 0.05

    # breakpoints: Instance 1 → K, Instance 2 → T//2
    instances = [
        ("Instance 1", _build_rewards_inst1(K, T), K),
        ("Instance 2", _build_rewards_inst2(K, T), T // 2),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (inst_label, rewards, bp) in zip(axes, instances):
        res = simulate_egreedy(K, T, eps, rewards, seed=7, track_means=True)
        means   = res["emp_means_trajectory"]    # (T, K)
        arm_seq = res["arm_sequence"]
        rounds  = np.arange(1, T + 1)

        for k in range(K):
            pulled = np.cumsum(arm_seq == k)
            valid  = pulled > 0
            ax.plot(rounds[valid], means[valid, k], linewidth=1.2,
                    label=f"arm {k}")

        ax.axvline(bp, color="grey", linestyle="--", linewidth=1,
                   label=f"Breakpoint (t={bp})")
        ax.set_title(f"{inst_label}  (K={K}, T={T}, ε={eps})", fontsize=10)
        ax.set_xlabel("Round (1-based)")
        ax.set_ylabel("Empirical mean")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.05, 1.1)

    fig.suptitle("ε-Greedy: Empirical Mean Trajectories (single run)", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp2_mean_trajectories.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_worst_case_vs_T(df: pd.DataFrame) -> None:
    """Worst-case surrogate regret vs T (linear scaling check)."""
    eps_plot = [0.01, 0.05, 0.1]
    n_eps = len(eps_plot)
    n_K   = len(K_VALUES)

    fig, axes = plt.subplots(n_K, n_eps, figsize=(5 * n_eps, 4 * n_K), squeeze=False)

    T_arr = np.array(sorted(df["T"].unique()), dtype=float)

    for ki, K in enumerate(K_VALUES):
        for ei, eps in enumerate(eps_plot):
            ax  = axes[ki][ei]
            sub = df[(df.K == K) & (df.epsilon == eps)].sort_values("T")
            if sub.empty:
                continue

            ax.plot(sub["T"], sub["worst_regret"], "ko-",
                    linewidth=1.5, markersize=5, label="Worst-case regret")
            ax.plot(sub["T"], sub["T_over_8"], "g--",
                    linewidth=1.2, label="T/8")
            # linear fit
            if len(sub) >= 2:
                slope, intercept, *_ = scipy_stats.linregress(sub["T"], sub["worst_regret"])
                fit_T = np.linspace(sub["T"].min(), sub["T"].max(), 100)
                ax.plot(fit_T, slope * fit_T + intercept, "b:",
                        linewidth=1, label=f"linear fit (slope={slope:.3f})")

            ax.set_title(f"K={K}, ε={eps}", fontsize=9)
            ax.set_xlabel("T")
            ax.set_ylabel("Mean worst-case regret")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)

    fig.suptitle("ε-Greedy: Worst-Case Regret vs T (should scale linearly)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp2_worst_case.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Summary printing
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("Experiment 2 – Summary Statistics")
    print("=" * 80)

    print("\n--- Case-split accuracy (does dominant instance match theory?) ---")
    cs = df.groupby(["K", "T"])["case_split_correct"].mean()
    print(cs.to_string())

    print("\n--- Instance 1: tau ratio (empirical / geometric mean) ---")
    r1 = df.groupby(["K", "T", "epsilon"])["i1_tau_ratio"].mean()
    print(r1.to_string())

    print("\n--- Instance 2: B ratio (empirical / binomial mean) ---")
    df["i2_B_ratio"] = df["i2_mean_B"] / (df["i2_binom_mean_B"] + 1e-9)
    r2 = df.groupby(["K", "T", "epsilon"])["i2_B_ratio"].mean()
    print(r2.to_string())

    print("\n--- Worst-case regret vs T/8 (admissible settings) ---")
    adm = df[df["admissible"] == True].copy()
    if not adm.empty:
        adm["exceeds_T8_flag"] = adm["exceeds_T8"].fillna(False)
        frac = adm["exceeds_T8_flag"].mean()
        print(f"  Fraction of admissible (K,T,ε) settings where worst_regret >= T/8: "
              f"{frac:.1%}  ({int(adm['exceeds_T8_flag'].sum())}/{len(adm)})")
    else:
        print("  No admissible settings found (need T >= 16K).")

    print("\n--- Overall worst-case regret table (selected rows) ---")
    cols = ["K", "T", "epsilon", "i1_mean_regret", "i2_mean_regret",
            "worst_regret", "T_over_8", "case_split_correct"]
    sub = df[df["epsilon"].isin([0.01, 0.05, 0.2])][cols]
    print(sub.to_string(index=False))
    print("=" * 80 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(N_MC_run: int = N_MC) -> None:
    print("\n" + "=" * 80)
    print("Experiment 2 – ε-Greedy Hard Instance / Lower-Bound Replication")
    print("=" * 80)
    print(f"Using src modules : {_USE_SRC}")
    print(f"N_MC              : {N_MC_run}")
    print(f"K values          : {K_VALUES}")
    print(f"T values          : {T_VALUES}")
    print(f"ε values          : {EPSILON_VALUES}")
    print()

    # --- parameter sweep -------------------------------------------------
    print("Running Monte Carlo sweep …")
    df = run_sweep(N_MC=N_MC_run)

    # --- save CSV --------------------------------------------------------
    csv_cols = [c for c in df.columns if c not in ("taus", "regrets", "B_arr")]
    csv_path = os.path.join(RESULTS_DIR, "exp2_results.csv")
    df[csv_cols].to_csv(csv_path, index=False)
    print(f"\n  Saved {csv_path}")

    # --- summary ---------------------------------------------------------
    print_summary(df)

    # --- plots -----------------------------------------------------------
    print("Generating plots …")
    plot_regret_vs_epsilon(df)
    plot_tau_distributions(df)
    plot_mean_trajectories()
    plot_worst_case_vs_T(df)

    print("\n" + "=" * 80)
    print("Experiment 2 complete.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
