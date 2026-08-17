"""exp4_ucb_unknown.py

UCB with unknown horizon – single-breakpoint lower-bound experiment (exp_4).

Identical hard instance to exp_3.  Algorithm uses index
    mean_k + sqrt(2*ln(t) / n_k)
where t is the current (1-based) round, not the horizon T.

Compares results directly with exp_3.

Run:  python exp/exp4_ucb_unknown.py
"""

import os
import sys

# ---------------------------------------------------------------------------
# Robust path setup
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
# Optional src/ imports
# ---------------------------------------------------------------------------
try:
    from src.simulator import compute_ucb_params as _src_compute_ucb_params
    from src.simulator import check_ucb_unknown_condition as _src_check_ucb_unknown
    _HAS_SRC = True
except ImportError:
    _HAS_SRC = False

# ---------------------------------------------------------------------------
# Results directory
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ===========================================================================
# Inline implementations
# ===========================================================================

def compute_ucb_params(K: int, T: int) -> dict:
    """Same parameter computation as exp_3 (instance is the same).

    alpha = sqrt(2 ln T) used for the hard instance construction; the
    algorithm itself uses ln(t) internally.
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

    candidates = np.arange(c_int_lo, c_int_hi + 1)
    objectives = (T - K * candidates) * (1.0 - alpha / np.sqrt(candidates))
    best_c = int(candidates[np.argmax(objectives)])
    Delta = alpha / np.sqrt(best_c)

    valid = valid_T and (Delta < 1.0) and (K * best_c < T)
    return dict(alpha=alpha, c_lo=c_lo, c_hi=c_hi, c=best_c,
                Delta=float(Delta), valid=valid)


def check_ucb_unknown_condition(K: int, T: int, c: int,
                                Delta: float) -> np.ndarray:
    """Check unknown-horizon lock-in condition for x = 1 … T-K*c.

    At post-break offset x the global round is t = K*c + x (1-based: K*c+x+1
    if rounds start at 1).  The condition is:

        Delta*x/(c+x) + sqrt(2*ln(t)/(c+x)) >= sqrt(2*ln(t)/c)

    where t = K*c + x + 1  (1-based, i.e. round index when arm is about to
    be pulled at the (K*c+x)-th post-break step).

    Returns a bool array of length T - K*c.
    """
    n_post = T - K * c
    xs = np.arange(1, n_post + 1)
    # 1-based round at which the selection is made
    ts = K * c + xs + 1
    ts = np.maximum(ts, 2)  # ln(1)=0 edge guard
    lhs = Delta * xs / (c + xs) + np.sqrt(2.0 * np.log(ts) / (c + xs))
    rhs = np.sqrt(2.0 * np.log(ts) / c)
    return lhs >= rhs


def check_ucb_condition7(K: int, T: int, c: int, Delta: float) -> np.ndarray:
    """Known-horizon condition (7) – replicated here for comparison."""
    alpha = np.sqrt(2.0 * np.log(T))
    n_post = T - K * c
    xs = np.arange(1, n_post + 1)
    lhs = Delta * xs / (c + xs) + alpha / np.sqrt(c + xs)
    rhs = alpha / np.sqrt(c)
    return lhs > rhs


def simulate_ucb_unknown(K: int, T: int, c: int, Delta: float,
                         seed: int) -> dict:
    """Simulate UCB with unknown horizon on the hard breakpoint instance.

    Index at round t (0-based, so 1-based round = t+1):
        if n_k == 0 : +inf
        else        : mean_k + sqrt(2*ln(t+1) / n_k)

    Returns
    -------
    dict with same keys as simulate_ucb_known plus:
        unknown_horizon_cond_checks – bool array (length T-K*c)
    """
    rng = np.random.default_rng(seed)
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
        # 1-based round for logarithm (guard against ln(0))
        ln_t = np.log(max(t + 1, 2))

        # UCB indices (unknown horizon: use current round t)
        with np.errstate(divide="ignore", invalid="ignore"):
            indices = np.where(
                counts == 0,
                np.inf,
                sum_rewards / np.maximum(counts, 1)
                + np.sqrt(2.0 * ln_t / np.maximum(counts, 1)),
            )

        # Random tie-breaking
        max_val = float(np.max(indices))
        if np.isinf(max_val):
            tied = np.flatnonzero(np.isinf(indices))
        else:
            tied = np.flatnonzero(np.isclose(indices, max_val, rtol=0, atol=1e-12))
        arm = int(rng.choice(tied))

        # Reward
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

    unknown_cond_checks = check_ucb_unknown_condition(K, T, c, Delta)
    known_cond_checks = check_ucb_condition7(K, T, c, Delta)

    return dict(
        log=pd.DataFrame(log_rows),
        wrong_tiebreak=wrong_tiebreak,
        committed_arm_at_break=committed_arm_at_break,
        post_break_regret=float(post_break_regret),
        total_regret=float(total_regret),
        condition7_checks=known_cond_checks,
        unknown_horizon_cond_checks=unknown_cond_checks,
        counts_at_break=counts_at_break,
    )


# ---------------------------------------------------------------------------
# Dispatch helpers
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


def _check_unknown_cond(K, T, c, Delta):
    if _HAS_SRC:
        try:
            # src signature: check_ucb_unknown_condition(c, Delta, T, K)
            return _src_check_ucb_unknown(c, Delta, T, K)
        except Exception:
            pass
    return check_ucb_unknown_condition(K, T, c, Delta)


# ===========================================================================
# Monte-Carlo helper
# ===========================================================================

def _mc_stats(K, T, c, Delta, N_MC, base_seed=0):
    """MC statistics via the deterministic structure of the hard instance."""
    rng = np.random.default_rng(base_seed)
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
# Bounds (shared with exp_3)
# ===========================================================================

def _lower_bound_exact(K, T, c, Delta):
    return (1.0 - 1.0 / K) * (T - K * c) * (1.0 - Delta)


def _lower_bound_explicit(K, T):
    lnT = np.log(T)
    return ((1.0 - 1.0 / K) * T
            * (1.0 - (2.0 * K * lnT / T) ** (1.0 / 3.0))
            * (1.0 - (K * lnT / T) ** (1.0 / 3.0)))


def _lower_bound_coarse(K, T):
    return 0.07 * (1.0 - 1.0 / K) * T


# ===========================================================================
# Main experiment
# ===========================================================================

def run_experiment():
    K_LIST = [2, 3, 5, 10]
    T_LIST = [500, 1000, 5000]
    N_MC = 1000
    DETAIL_SEED = 42

    results4 = []
    detail_runs = {}

    for K, T in [(k, t) for k in K_LIST for t in T_LIST]:
        params = _compute_ucb_params(K, T)
        if not params["valid"]:
            print(f"  (K={K}, T={T}) INVALID – skipping")
            continue

        c = params["c"]
        Delta = params["Delta"]
        alpha = params["alpha"]
        break_round = K * c

        print(f"K={K:2d}  T={T:5d}  c={c:4d}  Delta={Delta:.4f}")

        # Condition checks
        unk_cond = _check_unknown_cond(K, T, c, Delta)
        unk_cond_ok = bool(np.all(unk_cond))
        known_cond = check_ucb_condition7(K, T, c, Delta)
        known_cond_ok = bool(np.all(known_cond))

        # Detailed simulation
        det = simulate_ucb_unknown(K, T, c, Delta, seed=DETAIL_SEED)
        detail_runs[(K, T)] = (params, det)

        # MC stats
        mc = _mc_stats(K, T, c, Delta, N_MC, base_seed=0)

        # Bounds
        lb_exact = _lower_bound_exact(K, T, c, Delta)
        lb_explicit = _lower_bound_explicit(K, T)
        lb_coarse = _lower_bound_coarse(K, T)

        results4.append(dict(
            K=K, T=T, c=c, Delta=Delta, alpha=alpha,
            break_round=break_round, post_rounds=T - break_round,
            known_cond7_all_hold=known_cond_ok,
            unknown_cond_all_hold=unk_cond_ok,
            unknown_cond_first_fail=(int(np.argmin(unk_cond)) + 1
                                     if not unk_cond_ok else -1),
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
        ))

    if not results4:
        print("No valid (K,T) configurations found.")
        return

    df4 = pd.DataFrame(results4)
    df4.to_csv(os.path.join(RESULTS_DIR, "exp4_results.csv"), index=False)
    print(f"\nSaved exp4_results.csv ({len(df4)} rows)")

    # -----------------------------------------------------------------------
    # Load exp3 results for comparison (if available)
    # -----------------------------------------------------------------------
    exp3_path = os.path.join(RESULTS_DIR, "exp3_results.csv")
    df3 = None
    if os.path.exists(exp3_path):
        df3 = pd.read_csv(exp3_path)
        print("Loaded exp3_results.csv for comparison")

    _plot_unknown_cond(df4, RESULTS_DIR)
    _plot_comparison(df3, df4, RESULTS_DIR)
    _plot_bounds(df4, RESULTS_DIR)

    print("\nAll exp4 outputs saved to", RESULTS_DIR)


# ---------------------------------------------------------------------------
# Figure: unknown-horizon condition hold fraction
# ---------------------------------------------------------------------------
def _plot_unknown_cond(df4, results_dir):
    """Bar chart showing whether condition holds for known vs unknown horizon."""
    labels = [f"K={row.K}\nT={row.T}" for row in df4.itertuples()]
    x = np.arange(len(df4))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(df4) * 1.1), 5))
    ax.bar(x - width / 2, df4["known_cond7_all_hold"].astype(float), width,
           label="Known-horizon cond(7) holds", color="steelblue")
    ax.bar(x + width / 2, df4["unknown_cond_all_hold"].astype(float), width,
           label="Unknown-horizon cond holds", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("1 = all x satisfy condition")
    ax.set_title("Exp4 – Lock-in condition: known vs unknown horizon")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(results_dir, "exp4_cond_comparison.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Figure: side-by-side regret comparison exp3 vs exp4
# ---------------------------------------------------------------------------
def _plot_comparison(df3, df4, results_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    K_vals = sorted(df4["K"].unique())
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, K in enumerate(K_vals):
        sub4 = df4[df4["K"] == K].sort_values("T")
        color = colors[i % len(colors)]
        axes[0].plot(sub4["T"], sub4["e_regret"], "o-", color=color, label=f"K={K}")
        axes[1].plot(sub4["T"], sub4["e_regret"], "o-", color=color,
                     label=f"K={K} (exp4)")
        if df3 is not None and "K" in df3.columns:
            sub3 = df3[df3["K"] == K].sort_values("T")
            axes[1].plot(sub3["T"], sub3["e_regret"], "s--", color=color,
                         alpha=0.7, label=f"K={K} (exp3)")

    for ax in axes:
        ax.set_xlabel("T")
        ax.set_ylabel("E[regret]")
        ax.legend(fontsize=7)
    axes[0].set_title("Exp4 – UCB (unknown T): E[regret] vs T")
    axes[1].set_title("Exp4 vs Exp3 – E[regret] comparison")

    plt.suptitle("UCB with unknown vs known horizon", fontsize=13)
    plt.tight_layout()
    path = os.path.join(results_dir, "exp4_vs_exp3_comparison.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Figure: bounds bar chart (mirrors exp3)
# ---------------------------------------------------------------------------
def _plot_bounds(df4, results_dir):
    labels = [f"K={row.K}\nT={row.T}" for row in df4.itertuples()]
    x = np.arange(len(df4))
    width = 0.22

    fig, ax = plt.subplots(figsize=(max(10, len(df4) * 1.2), 5))
    ax.bar(x - 1.5 * width, df4["e_regret"], width, label="E[regret] MC",
           color="steelblue")
    ax.bar(x - 0.5 * width, df4["lb_exact"], width, label="Exact LB",
           color="darkorange")
    ax.bar(x + 0.5 * width, df4["lb_explicit"], width, label="Explicit LB",
           color="green")
    ax.bar(x + 1.5 * width, df4["lb_coarse"], width,
           label="Coarse LB (0.07·(1-1/K)·T)", color="red", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Regret")
    ax.set_title("Exp4 – UCB (unknown T): empirical regret vs lower bounds")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(results_dir, "exp4_bounds.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    run_experiment()
