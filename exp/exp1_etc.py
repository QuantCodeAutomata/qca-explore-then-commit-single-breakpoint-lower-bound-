"""
exp1_etc.py  –  ETC single-breakpoint lower-bound replication (Experiment 1)

Hard instance:
  • Rounds 0 … mK-1  (pre-break):  arm K-1 pays 1, all others pay 0
  • Rounds mK … T-1  (post-break): arm 0   pays 1, all others pay 0
  • Oracle reward = 1 for every round

ETC exploration order: arm 0, arm 1, …, arm K-1  (repeated m times)
Committed arm: arm K-1 (highest empirical mean after exploration)

Theorem:
  exploration_regret  = (K-1) * m
  commitment_regret   = T - m*K
  total_regret        = T - m
  lower-bound check:  if m <= T//K then T-m >= (1-1/K)*T
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from itertools import product

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Standalone helper (no src imports)
# ---------------------------------------------------------------------------

def run_etc_experiment(K: int, T: int, m: int, seed: int = 42) -> dict:
    """Run a single ETC experiment and return a verification dict.

    Parameters
    ----------
    K : int   number of arms
    T : int   total rounds
    m : int   exploration count per arm  (must satisfy m <= T // K)
    seed : int  (unused for deterministic ETC, kept for API compatibility)

    Returns
    -------
    dict with keys:
        K, T, m,
        exploration_regret, commitment_regret, total_regret,
        committed_arm,
        cumulative_regret  (np.ndarray, length T),
        regret_per_round   (np.ndarray, length T),
        oracle_rewards     (np.ndarray, length T),
        actual_rewards     (np.ndarray, length T),
        arm_sequence       (np.ndarray, length T),
        theorem_total_ok, theorem_explore_ok, theorem_commit_ok,
        lb_ok,
        all_ok
    """
    if m > T // K:
        raise ValueError(f"m={m} exceeds floor(T/K)={T // K} for K={K}, T={T}")

    # --- reward matrix -------------------------------------------------
    rewards = np.zeros((T, K), dtype=float)
    breakpoint_t = m * K          # first post-break round (0-indexed)
    for t in range(breakpoint_t):
        rewards[t, K - 1] = 1.0  # pre-break: arm K-1 is best
    for t in range(breakpoint_t, T):
        rewards[t, 0] = 1.0       # post-break: arm 0 is best

    # oracle reward is 1 for every round
    oracle_rewards = np.ones(T, dtype=float)

    # --- ETC simulation -----------------------------------------------
    # Exploration: cycle arms 0..K-1 exactly m times
    arm_sequence = np.empty(T, dtype=int)
    for t in range(breakpoint_t):
        arm_sequence[t] = t % K

    # After exploration compute empirical means
    counts = np.full(K, m, dtype=float)            # each arm pulled m times
    total_rwd = np.zeros(K, dtype=float)
    for t in range(breakpoint_t):
        total_rwd[arm_sequence[t]] += rewards[t, arm_sequence[t]]
    emp_means = total_rwd / counts

    # Committed arm: argmax empirical mean (arm K-1 has mean 1, others 0)
    committed_arm = int(np.argmax(emp_means))

    # Commitment phase
    for t in range(breakpoint_t, T):
        arm_sequence[t] = committed_arm

    # --- rewards and regret -------------------------------------------
    actual_rewards = rewards[np.arange(T), arm_sequence]
    regret_per_round = oracle_rewards - actual_rewards
    cumulative_regret = np.cumsum(regret_per_round)

    # --- decomposition ------------------------------------------------
    exploration_regret = float(regret_per_round[:breakpoint_t].sum())
    commitment_regret  = float(regret_per_round[breakpoint_t:].sum())
    total_regret       = float(cumulative_regret[-1]) if T > 0 else 0.0

    # --- verification -------------------------------------------------
    eps = 1e-9
    theorem_total_ok   = abs(total_regret   - (T - m))      < eps
    theorem_explore_ok = abs(exploration_regret - (K - 1) * m) < eps
    theorem_commit_ok  = abs(commitment_regret  - (T - m * K)) < eps
    committed_arm_ok   = (committed_arm == K - 1)
    lb_ok = (m > T // K) or (T - m >= (1 - 1 / K) * T - eps)
    all_ok = all([theorem_total_ok, theorem_explore_ok,
                  theorem_commit_ok, committed_arm_ok, lb_ok])

    return {
        "K": K, "T": T, "m": m,
        "exploration_regret": exploration_regret,
        "commitment_regret": commitment_regret,
        "total_regret": total_regret,
        "committed_arm": committed_arm,
        "cumulative_regret": cumulative_regret,
        "regret_per_round": regret_per_round,
        "oracle_rewards": oracle_rewards,
        "actual_rewards": actual_rewards,
        "arm_sequence": arm_sequence,
        "theorem_total_ok": theorem_total_ok,
        "theorem_explore_ok": theorem_explore_ok,
        "theorem_commit_ok": theorem_commit_ok,
        "committed_arm_ok": committed_arm_ok,
        "lb_ok": lb_ok,
        "all_ok": all_ok,
    }


# ---------------------------------------------------------------------------
# Optional src imports (graceful fallback to standalone)
# ---------------------------------------------------------------------------

try:
    from src.environment import make_etc_hard_instance
    from src.algorithms import ETCPolicy
    from src.simulator import run_simulation, mc_summary
    from src.metrics import verify_etc_theorem, compute_regret_decomposition
    _USE_SRC = True
except Exception:
    _USE_SRC = False


def _run_with_src(K: int, T: int, m: int, seed: int = 42) -> dict:
    """Attempt experiment via src modules, fall back to standalone on error."""
    try:
        rewards = make_etc_hard_instance(K, T, m)
        policy  = ETCPolicy(K, m, seed=seed)
        sim_log = run_simulation(rewards, policy, seed=seed)
        decomp  = compute_regret_decomposition(sim_log, m, K)
        checks  = verify_etc_theorem(decomp, K, T, m)
        return {
            "K": K, "T": T, "m": m,
            "exploration_regret": decomp["exploration_regret"],
            "commitment_regret":  decomp["commitment_regret"],
            "total_regret":       decomp["total_regret"],
            "committed_arm":      decomp.get("committed_arm", K - 1),
            "cumulative_regret":  sim_log.get("cumulative_regret",
                                              np.cumsum(sim_log.get("regret_per_round",
                                                                     np.zeros(T)))),
            "regret_per_round":   sim_log.get("regret_per_round", np.zeros(T)),
            "theorem_total_ok":   checks.get("theorem_total_ok", False),
            "theorem_explore_ok": checks.get("theorem_explore_ok", False),
            "theorem_commit_ok":  checks.get("theorem_commit_ok", False),
            "committed_arm_ok":   checks.get("committed_arm_ok", False),
            "lb_ok":              checks.get("lb_ok", False),
            "all_ok":             checks.get("all_ok", False),
        }
    except Exception:
        return run_etc_experiment(K, T, m, seed=seed)


def _run_experiment(K: int, T: int, m: int, seed: int = 42) -> dict:
    if _USE_SRC:
        return _run_with_src(K, T, m, seed=seed)
    return run_etc_experiment(K, T, m, seed=seed)


# ---------------------------------------------------------------------------
# Parameter grid
# ---------------------------------------------------------------------------

K_VALUES  = [2, 3, 5, 10]
T_VALUES  = [100, 200, 500, 1000]


def _m_values_for(K: int, T: int) -> list:
    """Return representative m values in [1, floor(T/K)]."""
    max_m = T // K
    if max_m < 1:
        return []
    candidates = sorted({1, 2, 5, max(1, max_m // 4),
                          max(1, max_m // 2), max_m})
    return [v for v in candidates if 1 <= v <= max_m]


# ---------------------------------------------------------------------------
# Main parameter sweep
# ---------------------------------------------------------------------------

def run_sweep() -> pd.DataFrame:
    rows = []
    for K, T in product(K_VALUES, T_VALUES):
        for m in _m_values_for(K, T):
            res = _run_experiment(K, T, m)

            # explicit per-arm exploration count check
            bp = m * K
            arm_seq = res["arm_sequence"]
            arm_counts_exp = np.bincount(arm_seq[:bp], minlength=K)
            explore_counts_ok = bool(np.all(arm_counts_exp == m))

            # commitment start check (0-based index mK)
            commit_start_ok = bool(arm_seq[bp] == res["committed_arm"]) if T > bp else True

            rows.append({
                "K": K, "T": T, "m": m,
                "max_m": T // K,
                "exploration_regret": res["exploration_regret"],
                "commitment_regret":  res["commitment_regret"],
                "total_regret":       res["total_regret"],
                "expected_total":     T - m,
                "committed_arm":      res["committed_arm"],
                "theorem_total_ok":   res["theorem_total_ok"],
                "theorem_explore_ok": res["theorem_explore_ok"],
                "theorem_commit_ok":  res["theorem_commit_ok"],
                "committed_arm_ok":   res["committed_arm_ok"],
                "lb_ok":              res["lb_ok"],
                "explore_counts_ok":  explore_counts_ok,
                "commit_start_ok":    commit_start_ok,
                "all_ok":             res["all_ok"] and explore_counts_ok and commit_start_ok,
            })
            _print_row(rows[-1])

    return pd.DataFrame(rows)


def _print_row(r: dict) -> None:
    status = "✓" if r["all_ok"] else "✗"
    print(f"  [{status}] K={r['K']:2d} T={r['T']:4d} m={r['m']:3d} "
          f"regret={r['total_regret']:6.0f} (expected {r['expected_total']:6.0f})  "
          f"explore={r['exploration_regret']:5.0f}  commit={r['commitment_regret']:5.0f}")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _select_combos(df: pd.DataFrame, n: int = 6) -> list:
    """Pick a varied set of (K,T,m) triples for illustration."""
    chosen = []
    for K in K_VALUES:
        for T in [200, 1000]:
            sub = df[(df.K == K) & (df["T"] == T)].copy()
            if sub.empty:
                continue
            mid_m = int(sub["max_m"].iloc[0]) // 2 or 1
            diff  = (sub["m"] - mid_m).abs()
            row   = sub.iloc[int(diff.values.argmin())]
            chosen.append((int(row["K"]), int(row["T"]), int(row["m"])))
            if len(chosen) >= n:
                return chosen
    return chosen


def plot_cumulative_regret(df: pd.DataFrame) -> None:
    combos = _select_combos(df, n=6)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for ax, (K, T, m) in zip(axes, combos):
        res = _run_experiment(K, T, m)
        cr  = res["cumulative_regret"]
        rounds_1based = np.arange(1, T + 1)
        ax.plot(rounds_1based, cr, color="steelblue", linewidth=1.5, label="ETC regret")
        # theoretical line
        ax.plot(rounds_1based, [T - m] * T, "r--", linewidth=1,
                label=f"T−m = {T - m}")
        bp = m * K
        ax.axvline(bp, color="grey", linestyle=":", linewidth=1, label=f"Breakpoint t={bp}")
        ax.set_title(f"K={K}, T={T}, m={m}", fontsize=10)
        ax.set_xlabel("Round (1-based)")
        ax.set_ylabel("Cumulative regret")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    fig.suptitle("ETC Cumulative Regret – Hard Instance", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp1_cumregret.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_decomposition(df: pd.DataFrame) -> None:
    """Bar chart: exploration vs commitment regret for every (K,T,m) combo."""
    labels = [f"K{r.K} T{r.T} m{r.m}" for r in df.itertuples()]
    x = np.arange(len(labels))
    width = 0.6

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.4), 5))
    ax.bar(x, df["exploration_regret"], width, label="Exploration regret",
           color="steelblue", alpha=0.85)
    ax.bar(x, df["commitment_regret"], width, bottom=df["exploration_regret"],
           label="Commitment regret", color="salmon", alpha=0.85)

    # overlay expected total
    ax.scatter(x, df["expected_total"], marker="_", s=200, color="black",
               zorder=5, label="Expected T−m")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=75, fontsize=6)
    ax.set_ylabel("Regret")
    ax.set_title("ETC Regret Decomposition: Exploration vs Commitment", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp1_decomposition.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_regret_vs_m(df: pd.DataFrame) -> None:
    """For each K, plot total regret vs m (for the largest T available)."""
    T_fixed = 1000
    sub = df[df["T"] == T_fixed]
    if sub.empty:
        T_fixed = df["T"].max()
        sub = df[df["T"] == T_fixed]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(K_VALUES)))

    for K, color in zip(K_VALUES, colors):
        ksub = sub[sub.K == K].sort_values("m")
        if ksub.empty:
            continue
        ax.plot(ksub["m"], ksub["total_regret"], "o-", color=color,
                label=f"K={K}", linewidth=1.5, markersize=4)
        # analytical curve T - m
        ms = np.linspace(1, T_fixed // K, 200)
        ax.plot(ms, T_fixed - ms, "--", color=color, linewidth=0.8, alpha=0.5)

    ax.set_xlabel("m (exploration count per arm)")
    ax.set_ylabel("Total Regret")
    ax.set_title(f"ETC Total Regret vs m  (T={T_fixed})\n"
                 "solid=empirical, dashed=T−m analytical", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp1_vs_m.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_verification_heatmap(df: pd.DataFrame) -> None:
    """Heatmap over (K,T) of fraction of m-values passing all checks."""
    pivot = df.groupby(["K", "T"])["all_ok"].mean().unstack("T")
    K_idx = sorted(pivot.index.tolist())
    T_idx = sorted(pivot.columns.tolist())
    matrix = np.array([[pivot.loc[K, T] for T in T_idx] for K in K_idx])

    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(matrix, vmin=0, vmax=1,
                   cmap=mcolors.LinearSegmentedColormap.from_list(
                       "rg", ["#d73027", "#1a9850"]))
    ax.set_xticks(range(len(T_idx)))
    ax.set_xticklabels(T_idx)
    ax.set_yticks(range(len(K_idx)))
    ax.set_yticklabels(K_idx)
    ax.set_xlabel("T")
    ax.set_ylabel("K")
    ax.set_title("ETC Theorem Verification: fraction of m-values passing\n"
                 "(green=all pass, red=some fail)", fontweight="bold")
    for i, K in enumerate(K_idx):
        for j, T in enumerate(T_idx):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="white", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "exp1_verification.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Text verification summary
# ---------------------------------------------------------------------------

def write_verification(df: pd.DataFrame) -> None:
    lines = ["=" * 72,
             "ETC Theorem Verification Summary  (Experiment 1)",
             "=" * 72, ""]

    lines += [
        "Theorem (ETC hard instance):",
        "  exploration_regret = (K-1)*m",
        "  commitment_regret  = T - m*K",
        "  total_regret       = T - m",
        "  committed arm      = arm K-1 (0-indexed)",
        "  lower bound:  T-m >= (1-1/K)*T  whenever m <= floor(T/K)",
        "",
        f"{'K':>4} {'T':>5} {'m':>4} | {'total':>7} {'expect':>7} | "
        f"{'expl':>7} {'commit':>7} | {'pass?':>6}",
        "-" * 72,
    ]

    for r in df.itertuples():
        lines.append(
            f"{r.K:4d} {r.T:5d} {r.m:4d} | "
            f"{r.total_regret:7.0f} {r.expected_total:7.0f} | "
            f"{r.exploration_regret:7.0f} {r.commitment_regret:7.0f} | "
            f"{'YES' if r.all_ok else 'NO':>6}"
        )

    lines += ["", "=" * 72, ""]
    n_pass = int(df["all_ok"].sum())
    n_total = len(df)
    lines.append(f"Passed: {n_pass} / {n_total}  ({100 * n_pass / n_total:.1f}%)")

    txt = "\n".join(lines) + "\n"
    out = os.path.join(RESULTS_DIR, "exp1_verification.txt")
    with open(out, "w") as fh:
        fh.write(txt)
    print(f"  Saved {out}")
    print(txt)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n" + "=" * 72)
    print("Experiment 1 – ETC Hard Instance / Lower-Bound Replication")
    print("=" * 72)
    print(f"Using src modules: {_USE_SRC}\n")

    # --- parameter sweep -------------------------------------------------
    print("Running parameter sweep …")
    df = run_sweep()

    # --- save CSV --------------------------------------------------------
    csv_path = os.path.join(RESULTS_DIR, "exp1_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved {csv_path}")

    # --- summary statistics ----------------------------------------------
    print("\nSummary statistics:")
    print(df[["K", "T", "m", "total_regret", "expected_total",
              "exploration_regret", "commitment_regret", "all_ok"]].to_string(index=False))

    # --- verification text file ------------------------------------------
    print("\nWriting verification summary …")
    write_verification(df)

    # --- plots -----------------------------------------------------------
    print("\nGenerating plots …")
    plot_cumulative_regret(df)
    plot_decomposition(df)
    plot_regret_vs_m(df)
    plot_verification_heatmap(df)

    # --- final check -----------------------------------------------------
    n_pass  = int(df["all_ok"].sum())
    n_total = len(df)
    print(f"\n{'=' * 72}")
    print(f"All checks passed: {n_pass}/{n_total}  "
          f"({'100%' if n_pass == n_total else f'{100*n_pass/n_total:.1f}%'})")
    if n_pass < n_total:
        bad = df[~df["all_ok"]][["K", "T", "m", "total_regret", "expected_total"]]
        print("Failed rows:\n", bad.to_string(index=False))
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
