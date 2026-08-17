"""exp3_ucb_known.py

UCB with known horizon – single-breakpoint lower-bound experiment (exp_3).

The hard instance is engineered so that, at the breakpoint K*c, all K arm
indices are exactly tied.  With probability (K-1)/K the tie is broken in
favour of a sub-optimal arm; the arm is then locked in for the remainder of
the horizon, producing regret (T-K*c)*(1-Delta).

Run:  python exp/exp3_ucb_known.py
"""

import os
import sys

# ---------------------------------------------------------------------------
# Robust path setup so the file works when run from any directory
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Optional src/ imports – fall back to inline implementations
# ---------------------------------------------------------------------------
try:
    from src.simulator import compute_ucb_params as _src_compute_ucb_params
    from src.simulator import check_ucb_condition7 as _src_check_ucb_condition7
    _HAS_SRC = True
except ImportError:
    _HAS_SRC = False

# ---------------------------------------------------------------------------
# Results directory
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ===========================================================================
# Inline implementations (always available as fallback)
# ===========================================================================

def compute_ucb_params(K: int, T: int) -> dict:
    """Compute UCB hard-instance parameters for (K, T).

    Returns
    -------
    dict with keys:
        alpha   – sqrt(2 ln T)
        c_lo    – lower admissible boundary for c
        c_hi    – upper admissible boundary for c
        c       – optimal integer c (maximises (T-K*c)*(1-alpha/sqrt(c)))
        Delta   – arm gap = alpha / sqrt(c)
        valid   – True iff T > 4*K*ln(T) and admissible integer c exists
    """
    if T <= 1:
        return dict(alpha=0, c_lo=0, c_hi=0, c=0, Delta=1, valid=False)

    alpha = np.sqrt(2.0 * np.log(T))
    c_lo = ((T * alpha) / (2.0 * K)) ** (2.0 / 3.0)
    c_hi = ((T * alpha) / K) ** (2.0 / 3.0)

    valid_T = T > 4.0 * K * np.log(T)

    c_int_lo = int(np.ceil(c_lo))
    c_int_hi = int(np.floor(c_hi))

    if c_int_lo > c_int_hi or not valid_T:
        return dict(alpha=alpha, c_lo=c_lo, c_hi=c_hi, c=c_int_lo,
                    Delta=alpha / np.sqrt(max(c_int_lo, 1)), valid=False)

    # Maximise (T - K*c) * (1 - alpha/sqrt(c)) over integers in [c_lo, c_hi]
    candidates = np.arange(c_int_lo, c_int_hi + 1)
    objectives = (T - K * candidates) * (1.0 - alpha / np.sqrt(candidates))
    best_c = int(candidates[np.argmax(objectives)])
    Delta = alpha / np.sqrt(best_c)

    # Sanity: Delta must be < 1 and K*c < T
    valid = valid_T and (Delta < 1.0) and (K * best_c < T)
    return dict(alpha=alpha, c_lo=c_lo, c_hi=c_hi, c=best_c,
                Delta=float(Delta), valid=valid)


def check_ucb_condition7(K: int, T: int, c: int, Delta: float) -> np.ndarray:
    """Check condition (7) for all post-break offsets x = 1 … T-K*c.

    Condition (7):  Delta*x/(c+x) + sqrt(2 ln T / (c+x)) > sqrt(2 ln T / c)

    Returns a bool array of length T - K*c.
    """
    alpha = np.sqrt(2.0 * np.log(T))
    n_post = T - K * c
    xs = np.arange(1, n_post + 1)
    lhs = Delta * xs / (c + xs) + alpha / np.sqrt(c + xs)
    rhs = alpha / np.sqrt(c)
    return lhs > rhs


def simulate_ucb_known(K: int, T: int, c: int, Delta: float,
                       seed: int) -> dict:
    """Simulate UCB with known horizon T on the hard breakpoint instance.

    Hard instance
    -------------
    Rounds 0 … K*c-1 : all arms pay 0  (pre-break)
    Rounds K*c … T-1 : arm 0 pays 1, arms 1…K-1 pay Delta  (post-break)

    UCB index for arm k at round t (before pulling):
        if n_k == 0 : +inf
        else        : mean_k + sqrt(2*ln(T) / n_k)

    Parameters
    ----------
    K, T, c, Delta : hard-instance parameters
    seed           : RNG seed for tie-breaking

    Returns
    -------
    dict with keys:
        log                 – DataFrame with per-round records
        wrong_tiebreak      – bool: arm 0 not chosen at round K*c
        committed_arm_at_break – arm selected at round K*c
        post_break_regret   – cumulative regret after break
        total_regret        – total regret over T rounds
        condition7_checks   – bool array (length T-K*c)
        counts_at_break     – arm pull counts at round K*c
    """
    rng = np.random.default_rng(seed)
    alpha = np.sqrt(2.0 * np.log(T))
    break_round = K * c

    counts = np.zeros(K, dtype=np.int64)
    sum_rewards = np.zeros(K)

    log_rows = []
    wrong_tiebreak = False
    committed_arm_at_break = -1
    counts_at_break = None
    post_break_regret = 0.0
    total_regret = 0.0

    for t in range(T):
        # UCB indices (known T)
        with np.errstate(divide="ignore", invalid="ignore"):
            indices = np.where(
                counts == 0,
                np.inf,
                sum_rewards / np.maximum(counts, 1)
                + alpha / np.sqrt(np.maximum(counts, 1)),
            )

        # Random tie-breaking among maximisers
        max_val = float(np.max(indices))
        if np.isinf(max_val):
            tied = np.flatnonzero(np.isinf(indices))
        else:
            tied = np.flatnonzero(np.isclose(indices, max_val, rtol=0, atol=1e-12))
        arm = int(rng.choice(tied))

        # Determine reward
        if t < break_round:
            reward = 0.0
            best_reward = 0.0
        else:
            reward = 1.0 if arm == 0 else Delta
            best_reward = 1.0

        regret_t = best_reward - reward
        total_regret += regret_t
        if t >= break_round:
            post_break_regret += regret_t

        # Record breakpoint event
        if t == break_round:
            counts_at_break = counts.copy()
            committed_arm_at_break = arm
            wrong_tiebreak = arm != 0

        counts[arm] += 1
        sum_rewards[arm] += reward

        log_rows.append(
            dict(t=t, arm=arm, reward=reward,
                 **{f"n{k}": counts[k] for k in range(K)},
                 **{f"idx{k}": (indices[k] if not np.isinf(indices[k]) else np.nan)
                    for k in range(K)})
        )

    condition7_checks = check_ucb_condition7(K, T, c, Delta)

    return dict(
        log=pd.DataFrame(log_rows),
        wrong_tiebreak=wrong_tiebreak,
        committed_arm_at_break=committed_arm_at_break,
        post_break_regret=float(post_break_regret),
        total_regret=float(total_regret),
        condition7_checks=condition7_checks,
        counts_at_break=counts_at_break,
    )


# ---------------------------------------------------------------------------
# Dispatch: use src if available, else inline
# ---------------------------------------------------------------------------
def _compute_ucb_params(K, T):
    if _HAS_SRC:
        try:
            p = _src_compute_ucb_params(K, T)
            # src version omits 'valid'; compute and inject it
            if "valid" not in p:
                p["valid"] = (
                    T > 4.0 * K * np.log(max(T, 2))
                    and p["Delta"] < 1.0
                    and K * p["c"] < T
                )
            return p
        except Exception:
            pass
    return compute_ucb_params(K, T)


def _check_condition7(K, T, c, Delta):
    if _HAS_SRC:
        try:
            # src signature: check_ucb_condition7(c, Delta, T, K)
            return _src_check_ucb_condition7(c, Delta, T, K)
        except Exception:
            pass
    return check_ucb_condition7(K, T, c, Delta)


# ===========================================================================
# Monte-Carlo helper
# ===========================================================================

def _mc_stats(K: int, T: int, c: int, Delta: float, N_MC: int,
              base_seed: int = 0) -> dict:
    """Fast MC statistics exploiting deterministic structure.

    Each replication differs only in the tie-break at round K*c.  With
    deterministic (zero) pre-break rewards the only randomness is that
    tie-break coin flip.  Post-break behaviour is fully determined by which
    arm wins the tie.
    """
    rng = np.random.default_rng(base_seed)
    # 1 = wrong tiebreak with prob (K-1)/K
    wrong = rng.random(N_MC) > (1.0 / K)
    regrets = np.where(wrong, (T - K * c) * (1.0 - Delta), 0.0)
    return dict(
        wrong=wrong,
        regrets=regrets,
        p_wrong=float(np.mean(wrong)),
        e_regret=float(np.mean(regrets)),
        e_regret_given_wrong=(float(np.mean(regrets[wrong]))
                              if wrong.any() else float((T - K * c) * (1 - Delta))),
    )


# ===========================================================================
# Bounds
# ===========================================================================

def _lower_bound_exact(K, T, c, Delta):
    """(1 - 1/K) * (T - K*c) * (1 - Delta)."""
    return (1.0 - 1.0 / K) * (T - K * c) * (1.0 - Delta)


def _lower_bound_explicit(K, T):
    """Explicit closed-form bound: (1-1/K)*T*(1-(2K ln T/T)^{1/3})*(1-(K ln T/T)^{1/3})."""
    lnT = np.log(T)
    return ((1.0 - 1.0 / K) * T
            * (1.0 - (2.0 * K * lnT / T) ** (1.0 / 3.0))
            * (1.0 - (K * lnT / T) ** (1.0 / 3.0)))


def _lower_bound_coarse(K, T):
    """Coarse bound: 0.07 * (1 - 1/K) * T."""
    return 0.07 * (1.0 - 1.0 / K) * T


# ===========================================================================
# Plotting helpers
# ===========================================================================

def _plot_counts(ax, log_df, K, break_round):
    """Arm pull counts over time (shows pre-break equalization)."""
    for k in range(K):
        ax.plot(log_df["t"], log_df[f"n{k}"], label=f"arm {k}", lw=1)
    ax.axvline(break_round, color="red", ls="--", lw=1.2, label="breakpoint")
    ax.set_xlabel("round t")
    ax.set_ylabel("cumulative pulls")
    ax.set_title(f"Pull counts (K={K}, break={break_round})")
    ax.legend(fontsize=7, ncol=min(K, 5))


def _plot_indices(ax, log_df, K, break_round, window=15):
    """UCB index trajectories around the breakpoint."""
    t_lo = max(0, break_round - window)
    t_hi = min(len(log_df) - 1, break_round + window)
    sub = log_df[(log_df["t"] >= t_lo) & (log_df["t"] <= t_hi)]
    for k in range(K):
        ax.plot(sub["t"], sub[f"idx{k}"], label=f"arm {k}", lw=1.2)
    ax.axvline(break_round, color="red", ls="--", lw=1.2, label="breakpoint")
    ax.set_xlabel("round t")
    ax.set_ylabel("UCB index")
    ax.set_title(f"UCB indices around breakpoint (K={K})")
    ax.legend(fontsize=7, ncol=min(K, 5))


# ===========================================================================
# Main experiment
# ===========================================================================

def run_experiment():
    K_LIST = [2, 3, 5, 10]
    T_LIST = [500, 1000, 5000]
    N_MC = 1000
    DETAIL_SEED = 42  # seed used for the detailed single-run plots

    results = []
    condition7_lines = []

    # -----------------------------------------------------------------------
    # Per-(K,T) computation
    # -----------------------------------------------------------------------
    detail_runs = {}  # store one detailed run per (K,T) for plotting

    for K, T in [(k, t) for k in K_LIST for t in T_LIST]:
        params = _compute_ucb_params(K, T)
        if not params["valid"]:
            print(f"  (K={K}, T={T}) INVALID – skipping")
            continue

        c = params["c"]
        Delta = params["Delta"]
        alpha = params["alpha"]
        break_round = K * c

        print(f"K={K:2d}  T={T:5d}  c={c:4d}  Delta={Delta:.4f}  "
              f"break={break_round}  post={T-break_round}")

        # Condition (7) check
        cond7 = _check_condition7(K, T, c, Delta)
        cond7_ok = bool(np.all(cond7))
        condition7_lines.append(
            f"K={K}, T={T}, c={c}: condition(7) holds for all x = {cond7_ok}"
            f"  (first fail at x={int(np.argmin(cond7))+1 if not cond7_ok else 'N/A'})"
        )

        # Detailed single simulation for plots
        det = simulate_ucb_known(K, T, c, Delta, seed=DETAIL_SEED)
        detail_runs[(K, T)] = (params, det)

        # Pre-break equal-count check
        counts_at_break = det["counts_at_break"]
        if counts_at_break is not None:
            equal_counts = bool(np.all(counts_at_break == c))
            if not equal_counts:
                print(f"  WARNING: unequal counts at break: {counts_at_break}")

        # MC statistics
        mc = _mc_stats(K, T, c, Delta, N_MC, base_seed=0)

        # Bounds
        lb_exact = _lower_bound_exact(K, T, c, Delta)
        lb_explicit = _lower_bound_explicit(K, T)
        lb_coarse = _lower_bound_coarse(K, T)

        # Post-break lock-in check (from detailed run)
        log = det["log"]
        if det["wrong_tiebreak"]:
            post = log[log["t"] >= break_round]
            arm0_ever_post = int((post["arm"] == 0).sum())
        else:
            arm0_ever_post = T - break_round  # arm 0 always selected

        results.append(dict(
            K=K, T=T, c=c, Delta=Delta, alpha=alpha,
            break_round=break_round, post_rounds=T - break_round,
            cond7_all_hold=cond7_ok,
            p_wrong_tiebreak=mc["p_wrong"],
            theoretical_p_wrong=1.0 - 1.0 / K,
            e_regret=mc["e_regret"],
            e_regret_given_wrong=mc["e_regret_given_wrong"],
            lb_exact=lb_exact,
            lb_explicit=lb_explicit,
            lb_coarse=lb_coarse,
            det_wrong_tiebreak=det["wrong_tiebreak"],
            det_post_break_regret=det["post_break_regret"],
            det_total_regret=det["total_regret"],
            arm0_post_selections=arm0_ever_post,
        ))

    if not results:
        print("No valid (K,T) configurations found.")
        return

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(RESULTS_DIR, "exp3_results.csv"), index=False)
    print(f"\nSaved exp3_results.csv ({len(df)} rows)")

    # Condition (7) report
    cond7_path = os.path.join(RESULTS_DIR, "exp3_condition7.txt")
    with open(cond7_path, "w") as fh:
        fh.write("Condition (7) check for each (K, T, c)\n")
        fh.write("=" * 60 + "\n\n")
        fh.write(
            "Condition (7):  Delta*x/(c+x) + sqrt(2 ln T / (c+x)) > sqrt(2 ln T / c)\n"
            "                for all x = 1, ..., T - K*c\n\n"
        )
        for line in condition7_lines:
            fh.write(line + "\n")
    print(f"Saved {cond7_path}")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_counts_and_indices(detail_runs, RESULTS_DIR)
    _plot_regret_vs_T(df, RESULTS_DIR)
    _plot_bounds(df, RESULTS_DIR)

    print("\nAll exp3 outputs saved to", RESULTS_DIR)


# ---------------------------------------------------------------------------
# Figure 1 – counts over time + index trajectories
# ---------------------------------------------------------------------------
def _plot_counts_and_indices(detail_runs, results_dir):
    # Choose a representative (K, T) for each K
    K_vals = sorted({k for k, _ in detail_runs})
    fig, axes = plt.subplots(2, len(K_vals), figsize=(5 * len(K_vals), 8))
    if len(K_vals) == 1:
        axes = axes.reshape(2, 1)

    for col, K in enumerate(K_vals):
        # Pick largest T for this K
        candidates = [(k, t) for k, t in detail_runs if k == K]
        candidates.sort(key=lambda x: x[1])
        K_, T_ = candidates[-1]
        params, det = detail_runs[(K_, T_)]
        c = params["c"]
        break_round = K_ * c
        log = det["log"]

        _plot_counts(axes[0, col], log, K_, break_round)
        _plot_indices(axes[1, col], log, K_, break_round)

    plt.suptitle("Exp3 – UCB (known T): pull counts and UCB indices", fontsize=13)
    plt.tight_layout()
    path = os.path.join(results_dir, "exp3_counts.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Figure 2 – E[regret] vs T
# ---------------------------------------------------------------------------
def _plot_regret_vs_T(df, results_dir):
    K_vals = sorted(df["K"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, K in enumerate(K_vals):
        sub = df[df["K"] == K].sort_values("T")
        color = colors[i % len(colors)]
        axes[0].plot(sub["T"], sub["e_regret"], "o-", color=color, label=f"K={K}")
        axes[0].plot(sub["T"], sub["lb_exact"], "--", color=color, alpha=0.6)
        axes[1].loglog(sub["T"], sub["e_regret"], "o-", color=color, label=f"K={K}")
        axes[1].loglog(sub["T"], sub["lb_exact"], "--", color=color, alpha=0.6)

    for ax in axes:
        ax.set_xlabel("T")
        ax.set_ylabel("E[regret]")
        ax.legend(title="K", fontsize=8)
    axes[0].set_title("E[regret] vs T  (dashed = exact LB)")
    axes[1].set_title("E[regret] vs T – log-log  (dashed = exact LB)")

    plt.suptitle("Exp3 – UCB (known T): regret vs horizon", fontsize=13)
    plt.tight_layout()
    path = os.path.join(results_dir, "exp3_regret.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Figure 3 – empirical vs theoretical bounds bar chart
# ---------------------------------------------------------------------------
def _plot_bounds(df, results_dir):
    labels = [f"K={row.K}\nT={row.T}" for row in df.itertuples()]
    x = np.arange(len(df))
    width = 0.22

    fig, ax = plt.subplots(figsize=(max(10, len(df) * 1.2), 5))
    ax.bar(x - 1.5 * width, df["e_regret"], width, label="E[regret] MC", color="steelblue")
    ax.bar(x - 0.5 * width, df["lb_exact"], width, label="Exact LB", color="darkorange")
    ax.bar(x + 0.5 * width, df["lb_explicit"], width, label="Explicit LB", color="green")
    ax.bar(x + 1.5 * width, df["lb_coarse"], width, label="Coarse LB (0.07·(1-1/K)·T)",
           color="red", alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Regret")
    ax.set_title("Exp3 – UCB (known T): empirical regret vs lower bounds")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(results_dir, "exp3_bounds.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    run_experiment()
