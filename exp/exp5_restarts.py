"""exp5_restarts.py

Periodic restart lower-bound experiment (exp_5).

Stage A – Stationary restart cost
    Illustrates that more restarts (larger d) increases regret on stationary
    instances.  Reference scale: sqrt(K * d * T).

Stage B – Composition (non-stationary with embedded hard instances)
    Embeds lower-bound hard instances in Gamma_T of d segments; the remaining
    segments use a stationary instance.  Tests four base algorithms and
    compares empirical regret against theorem benchmarks.

Run:  python exp/exp5_restarts.py
"""

import os
import sys

# ---------------------------------------------------------------------------
# Path setup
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
    from src.environment import (make_stationary_instance,
                                 make_segmented_instance)
    from src.algorithms import (UCBKnownPolicy, UCBUnknownPolicy,
                                ETCPolicy, EpsilonGreedyPolicy)
    _HAS_SRC = True
except ImportError:
    _HAS_SRC = False

# ---------------------------------------------------------------------------
# Results directory
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ===========================================================================
# Inline policy implementations
# ===========================================================================

class _ETCPolicy:
    """Explore-then-commit: pull each arm m times then commit to empirical best."""

    def __init__(self, K: int, m: int, seed: int = 0):
        self.K = K
        self.m = m
        self._counts = np.zeros(K, dtype=np.int64)
        self._sum = np.zeros(K)
        self._t = 0
        self._rng = np.random.default_rng(seed)

    def reset(self):
        self._counts[:] = 0
        self._sum[:] = 0
        self._t = 0

    def select_action(self) -> int:
        if self._t < self.K * self.m:
            return int(self._t % self.K)
        means = np.where(self._counts > 0, self._sum / self._counts, 0.0)
        best = np.flatnonzero(means == means.max())
        return int(self._rng.choice(best))

    def update(self, action: int, reward: float):
        self._counts[action] += 1
        self._sum[action] += reward
        self._t += 1


class _EpsilonGreedyPolicy:
    """Epsilon-greedy with fixed epsilon and initial forced exploration."""

    def __init__(self, K: int, epsilon: float = 0.1, seed: int = 0):
        self.K = K
        self.epsilon = epsilon
        self._counts = np.zeros(K, dtype=np.int64)
        self._sum = np.zeros(K)
        self._rng = np.random.default_rng(seed)

    def reset(self):
        self._counts[:] = 0
        self._sum[:] = 0

    def select_action(self) -> int:
        if np.any(self._counts == 0):
            return int(np.argmin(self._counts))
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.K))
        means = self._sum / self._counts
        best = np.flatnonzero(means == means.max())
        return int(self._rng.choice(best))

    def update(self, action: int, reward: float):
        self._counts[action] += 1
        self._sum[action] += reward


class _UCBKnownPolicy:
    """UCB with known horizon H: index = mean + sqrt(2 ln H / n)."""

    def __init__(self, K: int, H: int, seed: int = 0):
        self.K = K
        self.H = H
        self._alpha = np.sqrt(2.0 * np.log(max(H, 2)))
        self._counts = np.zeros(K, dtype=np.int64)
        self._sum = np.zeros(K)
        self._rng = np.random.default_rng(seed)

    def reset(self):
        self._counts[:] = 0
        self._sum[:] = 0

    def select_action(self) -> int:
        with np.errstate(divide="ignore"):
            idx = np.where(
                self._counts == 0,
                np.inf,
                self._sum / np.maximum(self._counts, 1)
                + self._alpha / np.sqrt(np.maximum(self._counts, 1)),
            )
        max_val = float(np.max(idx))
        tied = (np.flatnonzero(np.isinf(idx)) if np.isinf(max_val)
                else np.flatnonzero(np.isclose(idx, max_val, rtol=0, atol=1e-12)))
        return int(self._rng.choice(tied))

    def update(self, action: int, reward: float):
        self._counts[action] += 1
        self._sum[action] += reward


class _UCBUnknownPolicy:
    """UCB with unknown horizon: index = mean + sqrt(2 ln t / n), t = local pull count."""

    def __init__(self, K: int, seed: int = 0):
        self.K = K
        self._counts = np.zeros(K, dtype=np.int64)
        self._sum = np.zeros(K)
        self._t = 0
        self._rng = np.random.default_rng(seed)

    def reset(self):
        self._counts[:] = 0
        self._sum[:] = 0
        self._t = 0

    def select_action(self) -> int:
        self._t += 1
        ln_t = np.log(max(self._t, 2))
        with np.errstate(divide="ignore"):
            idx = np.where(
                self._counts == 0,
                np.inf,
                self._sum / np.maximum(self._counts, 1)
                + np.sqrt(2.0 * ln_t / np.maximum(self._counts, 1)),
            )
        max_val = float(np.max(idx))
        tied = (np.flatnonzero(np.isinf(idx)) if np.isinf(max_val)
                else np.flatnonzero(np.isclose(idx, max_val, rtol=0, atol=1e-12)))
        return int(self._rng.choice(tied))

    def update(self, action: int, reward: float):
        self._counts[action] += 1
        self._sum[action] += reward


# Always use the inline policy implementations in exp files.
# The inline classes below are fully self-contained and have a consistent
# interface regardless of whether src/ is available.
ETCPolicy = _ETCPolicy
EpsilonGreedyPolicy = _EpsilonGreedyPolicy
UCBKnownPolicy = _UCBKnownPolicy
UCBUnknownPolicy = _UCBUnknownPolicy


# ===========================================================================
# RestartWrapper
# ===========================================================================

class RestartWrapper:
    """Wraps any bandit policy to reset every L = T // d rounds.

    Parameters
    ----------
    policy_factory : callable
        Returns a fresh policy instance on each call.
    T : int
        Total horizon.
    d : int
        Number of restarts (segments).  Period L = T // d.
    """

    def __init__(self, policy_factory, T: int, d: int):
        self.policy_factory = policy_factory
        self.T = T
        self.d = d
        self.L = T // d
        self._local_t = 0   # rounds elapsed in current segment
        # Probe once whether the policy select_action needs a t argument
        _probe = policy_factory()
        try:
            _probe.select_action(1)
            self._pass_t = True
        except TypeError:
            self._pass_t = False
        self.policy = policy_factory()

    def reset(self):
        """Hard reset: fresh policy instance, local counter cleared."""
        self.policy = self.policy_factory()
        self._local_t = 0

    def select_action(self, t: int = None) -> int:
        """t is global round (0-based).  Policy resets at multiples of L."""
        if t is not None and t > 0 and t % self.L == 0:
            self.reset()
        local_1based = self._local_t + 1
        if self._pass_t:
            return int(self.policy.select_action(local_1based))
        return int(self.policy.select_action())

    def update(self, action: int, reward: float):
        self.policy.update(action, reward)
        self._local_t += 1


# ===========================================================================
# Inline environment helpers
# ===========================================================================

def _ucb_params_local(K: int, L: int) -> dict:
    """Compute hard-instance parameters for local horizon L."""
    if L <= 1 or K <= 0:
        return dict(valid=False, c=0, Delta=1.0, alpha=0.0)
    if L <= 1:
        return dict(valid=False, c=0, Delta=1.0, alpha=0.0)

    alpha = np.sqrt(2.0 * np.log(max(L, 2)))
    c_lo = ((L * alpha) / (2.0 * K)) ** (2.0 / 3.0)
    c_hi = ((L * alpha) / K) ** (2.0 / 3.0)

    valid_L = L > 4.0 * K * np.log(max(L, 2))
    c_int_lo = int(np.ceil(c_lo))
    c_int_hi = int(np.floor(c_hi))

    if c_int_lo > c_int_hi or not valid_L:
        return dict(valid=False, c=max(c_int_lo, 1), Delta=1.0, alpha=alpha)

    candidates = np.arange(c_int_lo, c_int_hi + 1)
    objectives = (L - K * candidates) * (1.0 - alpha / np.sqrt(candidates))
    best_c = int(candidates[np.argmax(objectives)])
    Delta = float(alpha / np.sqrt(best_c))

    valid = (Delta < 1.0) and (K * best_c < L)
    return dict(valid=valid, c=best_c, Delta=Delta, alpha=alpha)


def _make_stationary_rewards(K: int, L: int, gap: float, seed: int) -> np.ndarray:
    """(L, K) Bernoulli reward array, arm 0 mean = 0.5+gap, others 0.5."""
    rng = np.random.default_rng(seed)
    means = np.array([0.5 + gap] + [0.5] * (K - 1))
    return rng.binomial(1, means, size=(L, K)).astype(float)


def _make_hard_rewards(K: int, L: int, c: int, Delta: float) -> np.ndarray:
    """(L, K) deterministic hard-instance reward array."""
    rewards = np.zeros((L, K))
    if K * c < L:
        rewards[K * c:, 0] = 1.0
        rewards[K * c:, 1:] = Delta
    return rewards


def _make_oracle_rewards(K: int, L: int, c: int, Delta: float,
                         stationary: bool, gap: float) -> np.ndarray:
    """Best per-round reward (arm-0 always optimal)."""
    if stationary:
        return np.full(L, 0.5 + gap)
    else:
        oracle = np.zeros(L)
        if K * c < L:
            oracle[K * c:] = 1.0  # arm 0 optimal post-break
        return oracle


def _run_bandit(wrapper_or_policy, rewards: np.ndarray) -> tuple:
    """Run bandit on pregenerated (T, K) rewards matrix.

    Returns (actual_rewards array, arms_selected array).
    """
    T, K = rewards.shape
    actual = np.empty(T)
    arms = np.empty(T, dtype=int)
    for t in range(T):
        arm = wrapper_or_policy.select_action(t=t)
        r = float(rewards[t, arm])
        wrapper_or_policy.update(arm, r)
        actual[t] = r
        arms[t] = arm
    return actual, arms


# ===========================================================================
# Stage A – Stationary restart cost (vectorised over N_MC replications)
# ===========================================================================

def _run_eps_greedy_batch(K: int, T: int, d: int, GAP: float,
                          epsilon: float, N_MC: int, seed: int) -> np.ndarray:
    """Vectorised epsilon-greedy with periodic restarts on stationary instance.

    Processes all N_MC replications simultaneously using numpy arrays.
    Returns regret array of shape (N_MC,).
    """
    rng = np.random.default_rng(seed)
    L = T // d
    means = np.array([0.5 + GAP] + [0.5] * (K - 1))
    oracle_per_round = 0.5 + GAP

    # Pre-draw exploration mask and random explore-arms: (N_MC, T)
    do_explore = rng.random((N_MC, T)) < epsilon
    explore_arm = rng.integers(K, size=(N_MC, T))

    # Pre-draw rewards from stationary Bernoulli: (N_MC, T, K)
    rewards = (rng.random((N_MC, T, K)) < means).astype(np.float32)

    counts = np.zeros((N_MC, K), dtype=np.int64)
    sums = np.zeros((N_MC, K), dtype=np.float64)
    regrets = np.zeros(N_MC)
    mc_idx = np.arange(N_MC)

    for t in range(T):
        # Periodic restart: reset policy state at segment boundaries
        if t > 0 and t % L == 0:
            counts[:] = 0
            sums[:] = 0

        # Empirical means (0 for unvisited arms)
        with np.errstate(divide="ignore", invalid="ignore"):
            est = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)

        exploit_arm = np.argmax(est, axis=1)          # (N_MC,)
        arms = np.where(do_explore[:, t], explore_arm[:, t], exploit_arm)

        r = rewards[mc_idx, t, arms]                   # (N_MC,)
        counts[mc_idx, arms] += 1
        sums[mc_idx, arms] += r
        regrets += oracle_per_round - r

    return regrets


def run_stage_a(K_LIST, T_LIST, D_LIST, GAP, N_MC):
    """Stationary instance: show regret grows with d (vectorised simulation)."""
    rows = []
    for K in K_LIST:
        for T in T_LIST:
            valid_ds = [d for d in D_LIST if T % d == 0]
            for d in valid_ds:
                L = T // d
                regrets_arr = _run_eps_greedy_batch(
                    K, T, d, GAP, epsilon=0.1, N_MC=N_MC, seed=d * 31 + K)
                rows.append(dict(
                    K=K, T=T, d=d, L=L,
                    mean_regret=float(regrets_arr.mean()),
                    std_regret=float(regrets_arr.std()),
                    ref_scale=float(np.sqrt(K * d * T)),
                ))
                print(f"  StageA K={K} T={T} d={d:2d}: "
                      f"E[R]={regrets_arr.mean():.1f}  ref={np.sqrt(K*d*T):.1f}")

    return pd.DataFrame(rows)


# ===========================================================================
# Stage B – Composition
# ===========================================================================

def _theorem_benchmark(K, T, d, Gamma_T, a_coeff):
    """Compute theorem benchmark for one configuration."""
    if Gamma_T > d:
        return a_coeff * T
    return ((Gamma_T / d) * a_coeff * T
            + (1.0 / 20.0) * (1.0 - Gamma_T / d) * np.sqrt(K * d * T))


def run_stage_b(K, T, D_LIST, GAMMA_FRACS, N_MC):
    """Composition experiment with embedded hard instances."""
    # a coefficients for theorem benchmarks
    a_etc = 1.0 - 1.0 / K
    a_eps = 0.125
    a_ucb = 0.07 * (1.0 - 1.0 / K)

    rows = []
    for d in D_LIST:
        if T % d != 0:
            continue
        L = T // d

        # Gamma_T values to test
        gamma_vals = sorted(set(
            max(1, int(np.round(f * d))) for f in GAMMA_FRACS
        ))
        gamma_vals = [g for g in gamma_vals if 0 < g <= d]

        # Precompute local hard-instance params for one segment
        local_params = _ucb_params_local(K, L)
        c_local = local_params["c"] if local_params["valid"] else max(1, L // (4 * K))
        Delta_local = local_params["Delta"] if local_params["valid"] else 0.5

        for Gamma_T in gamma_vals:
            GAP = 0.1

            regret_results = {
                "etc_local": [], "eps_greedy": [],
                "ucb_local_L": [], "ucb_local_T": [],
                "ucb_unknown_local": [],
            }
            decomp_results = {k: {"hard": [], "stat": []} for k in regret_results}

            # Precompute deterministic parts (hard segments are the same every rep)
            seg_type = []
            base_rewards = np.zeros((T, K))   # hard-segment rewards (static)
            base_oracle = np.zeros(T)         # oracle (hard parts; stat filled per rep)
            for seg in range(d):
                start, end = seg * L, (seg + 1) * L
                if seg < Gamma_T:
                    base_rewards[start:end] = _make_hard_rewards(K, L, c_local, Delta_local)
                    base_oracle[start:end] = _make_oracle_rewards(
                        K, L, c_local, Delta_local, stationary=False, gap=GAP)
                    seg_type.append("hard")
                else:
                    base_oracle[start:end] = 0.5 + GAP   # stationary oracle is constant
                    seg_type.append("stat")

            hard_slices = [slice(s * L, (s + 1) * L)
                           for s, st in enumerate(seg_type) if st == "hard"]
            stat_slices = [slice(s * L, (s + 1) * L)
                           for s, st in enumerate(seg_type) if st == "stat"]
            stat_seg_indices = [s for s, st in enumerate(seg_type) if st == "stat"]

            for rep in range(N_MC):
                # Build reward array: copy deterministic base, fill stationary slots
                rewards = base_rewards.copy()
                oracle = base_oracle.copy()
                for idx, s in enumerate(stat_seg_indices):
                    sl = stat_slices[idx]
                    rewards[sl] = _make_stationary_rewards(K, L, GAP,
                                                           seed=rep * 1000 + s)

                def _regret(wrapper):
                    act, _ = _run_bandit(wrapper, rewards)
                    total_reg = float(np.sum(oracle - act))
                    # Decompose
                    hard_reg = sum(
                        float(np.sum(oracle[s * L:(s + 1) * L]
                                     - act[s * L:(s + 1) * L]))
                        for s, stype in enumerate(seg_type) if stype == "hard"
                    )
                    stat_reg = total_reg - hard_reg
                    return total_reg, hard_reg, stat_reg

                # --- ETC with local horizon L, m = L // (2*K) ---
                m_etc = max(1, L // (2 * K))
                w_etc = RestartWrapper(
                    lambda K=K, m=m_etc, rep=rep: _ETCPolicy(K, m, seed=rep),
                    T=T, d=d)
                r, h, s = _regret(w_etc)
                regret_results["etc_local"].append(r)
                decomp_results["etc_local"]["hard"].append(h)
                decomp_results["etc_local"]["stat"].append(s)

                # --- Epsilon-greedy ---
                w_eps = RestartWrapper(
                    lambda K=K, rep=rep: EpsilonGreedyPolicy(K=K, epsilon=0.1, seed=rep),
                    T=T, d=d)
                r, h, s = _regret(w_eps)
                regret_results["eps_greedy"].append(r)
                decomp_results["eps_greedy"]["hard"].append(h)
                decomp_results["eps_greedy"]["stat"].append(s)

                # --- UCB-known, using local L as horizon ---
                w_ucb_L = RestartWrapper(
                    lambda K=K, L=L, rep=rep: UCBKnownPolicy(K=K, H=L, seed=rep),
                    T=T, d=d)
                r, h, s = _regret(w_ucb_L)
                regret_results["ucb_local_L"].append(r)
                decomp_results["ucb_local_L"]["hard"].append(h)
                decomp_results["ucb_local_L"]["stat"].append(s)

                # --- UCB-known, using global T as horizon ---
                w_ucb_T = RestartWrapper(
                    lambda K=K, T=T, rep=rep: UCBKnownPolicy(K=K, H=T, seed=rep),
                    T=T, d=d)
                r, h, s = _regret(w_ucb_T)
                regret_results["ucb_local_T"].append(r)
                decomp_results["ucb_local_T"]["hard"].append(h)
                decomp_results["ucb_local_T"]["stat"].append(s)

                # --- UCB-unknown (uses local round counter via reset) ---
                w_ucb_unk = RestartWrapper(
                    lambda K=K, rep=rep: UCBUnknownPolicy(K=K, seed=rep),
                    T=T, d=d)
                r, h, s = _regret(w_ucb_unk)
                regret_results["ucb_unknown_local"].append(r)
                decomp_results["ucb_unknown_local"]["hard"].append(h)
                decomp_results["ucb_unknown_local"]["stat"].append(s)

            # Benchmarks
            bm_etc = _theorem_benchmark(K, T, d, Gamma_T, a_etc)
            bm_eps = _theorem_benchmark(K, T, d, Gamma_T, a_eps)
            bm_ucb = _theorem_benchmark(K, T, d, Gamma_T, a_ucb)

            for alg, reg_list in regret_results.items():
                arr = np.array(reg_list)
                if "etc" in alg:
                    bm = bm_etc
                elif "eps" in alg:
                    bm = bm_eps
                else:
                    bm = bm_ucb
                hard_arr = np.array(decomp_results[alg]["hard"])
                stat_arr = np.array(decomp_results[alg]["stat"])
                rows.append(dict(
                    K=K, T=T, d=d, L=L, Gamma_T=Gamma_T,
                    algorithm=alg,
                    mean_regret=float(arr.mean()),
                    std_regret=float(arr.std()),
                    mean_hard_regret=float(hard_arr.mean()),
                    mean_stat_regret=float(stat_arr.mean()),
                    benchmark=float(bm),
                ))
            print(f"  StageB d={d:2d} Gamma={Gamma_T}: "
                  f"ETC={np.mean(regret_results['etc_local']):.1f}  "
                  f"EPS={np.mean(regret_results['eps_greedy']):.1f}  "
                  f"UCB_L={np.mean(regret_results['ucb_local_L']):.1f}  "
                  f"UCB_T={np.mean(regret_results['ucb_local_T']):.1f}")

    return pd.DataFrame(rows)


# ===========================================================================
# Plotting helpers
# ===========================================================================

def _plot_stationary_regret(df_a, results_dir):
    """Regret vs d for stationary instances (Stage A)."""
    K_vals = sorted(df_a["K"].unique())
    T_vals = sorted(df_a["T"].unique())
    n_T = len(T_vals)

    fig, axes = plt.subplots(1, n_T, figsize=(5 * n_T, 5), sharey=False)
    if n_T == 1:
        axes = [axes]

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for col, T in enumerate(T_vals):
        ax = axes[col]
        sub_T = df_a[df_a["T"] == T]
        for i, K in enumerate(K_vals):
            sub = sub_T[sub_T["K"] == K].sort_values("d")
            ax.errorbar(sub["d"], sub["mean_regret"], yerr=sub["std_regret"],
                        marker="o", color=colors[i % len(colors)], label=f"K={K}",
                        capsize=3)
            # Reference line: sqrt(K*d*T)
            d_fine = np.linspace(sub["d"].min(), sub["d"].max(), 100)
            ax.plot(d_fine, np.sqrt(K * d_fine * T), "--",
                    color=colors[i % len(colors)], alpha=0.5, linewidth=1)

        ax.set_xlabel("d  (number of restarts)")
        ax.set_ylabel("E[regret]")
        ax.set_title(f"T = {T}\n(dashed = sqrt(K·d·T))")
        ax.legend(fontsize=8)

    plt.suptitle("Exp5 Stage A – Stationary instance: regret vs restart count d",
                 fontsize=12)
    plt.tight_layout()
    path = os.path.join(results_dir, "exp5_stationary_regret.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


def _plot_composition_regret(df_b, results_dir):
    """Regret vs d for each base algorithm (Stage B)."""
    algs = sorted(df_b["algorithm"].unique())
    gamma_vals = sorted(df_b["Gamma_T"].unique())
    n_alg = len(algs)

    fig, axes = plt.subplots(1, n_alg, figsize=(5 * n_alg, 5), sharey=False)
    if n_alg == 1:
        axes = [axes]

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for col, alg in enumerate(algs):
        ax = axes[col]
        sub_alg = df_b[df_b["algorithm"] == alg]
        for i, g in enumerate(gamma_vals):
            sub = sub_alg[sub_alg["Gamma_T"] == g].sort_values("d")
            if sub.empty:
                continue
            ax.errorbar(sub["d"], sub["mean_regret"], yerr=sub["std_regret"],
                        marker="o", color=colors[i % len(colors)],
                        label=f"Γ={g}", capsize=3)
            ax.plot(sub["d"], sub["benchmark"], "s--",
                    color=colors[i % len(colors)], alpha=0.6)

        ax.set_xlabel("d")
        ax.set_ylabel("E[regret]")
        ax.set_title(f"{alg}\n(dashed+square = benchmark)")
        ax.legend(fontsize=8)

    plt.suptitle("Exp5 Stage B – Composition: regret vs d per algorithm",
                 fontsize=12)
    plt.tight_layout()
    path = os.path.join(results_dir, "exp5_composition_regret.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


def _plot_decomposition(df_b, results_dir):
    """Stacked regret decomposition: hard-instance vs stationary-relearning."""
    algs = sorted(df_b["algorithm"].unique())
    # Use d that shows most contrast, one Gamma_T per plot
    d_vals = sorted(df_b["d"].unique())
    gamma_vals = sorted(df_b["Gamma_T"].unique())

    # Pick first Gamma_T and all d values for the decomposition
    g = gamma_vals[0]
    sub = df_b[df_b["Gamma_T"] == g].copy()

    n_alg = len(algs)
    fig, axes = plt.subplots(1, n_alg, figsize=(5 * n_alg, 5), sharey=False)
    if n_alg == 1:
        axes = [axes]

    for col, alg in enumerate(algs):
        ax = axes[col]
        sa = sub[sub["algorithm"] == alg].sort_values("d")
        if sa.empty:
            ax.set_title(alg + " (no data)")
            continue
        x = np.arange(len(sa))
        ax.bar(x, sa["mean_hard_regret"].values, label="Hard-instance regret",
               color="steelblue")
        ax.bar(x, sa["mean_stat_regret"].values,
               bottom=sa["mean_hard_regret"].values,
               label="Stationary-relearning regret", color="darkorange", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"d={d}" for d in sa["d"]], fontsize=8)
        ax.set_ylabel("E[regret]")
        ax.set_title(f"{alg}  (Γ={g})")
        ax.legend(fontsize=8)

    plt.suptitle(f"Exp5 – Regret decomposition (Gamma_T={g})", fontsize=12)
    plt.tight_layout()
    path = os.path.join(results_dir, "exp5_decomposition.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


def _plot_benchmark_comparison(df_b, results_dir):
    """Bar chart: empirical regret vs theorem benchmark per algorithm."""
    algs = sorted(df_b["algorithm"].unique())
    d_vals = sorted(df_b["d"].unique())
    gamma_vals = sorted(df_b["Gamma_T"].unique())

    # One plot per Gamma_T
    for g in gamma_vals:
        sub = df_b[df_b["Gamma_T"] == g]
        if sub.empty:
            continue
        n_d = len(d_vals)
        width = 0.35
        fig, axes = plt.subplots(1, len(algs), figsize=(5 * len(algs), 5),
                                  sharey=False)
        if len(algs) == 1:
            axes = [axes]

        for col, alg in enumerate(algs):
            ax = axes[col]
            sa = sub[sub["algorithm"] == alg].sort_values("d")
            if sa.empty:
                continue
            x = np.arange(len(sa))
            ax.bar(x - width / 2, sa["mean_regret"], width,
                   label="Empirical", color="steelblue")
            ax.bar(x + width / 2, sa["benchmark"], width,
                   label="Benchmark", color="darkorange", alpha=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels([f"d={d}" for d in sa["d"]], fontsize=8)
            ax.set_ylabel("Regret")
            ax.set_title(f"{alg}")
            ax.legend(fontsize=8)

        plt.suptitle(
            f"Exp5 Stage B – Empirical vs benchmark  (Γ={g})", fontsize=12)
        plt.tight_layout()
        path = os.path.join(results_dir, f"exp5_benchmark_gamma{g}.png")
        plt.savefig(path, dpi=120)
        plt.close()
        print(f"Saved {path}")


# ===========================================================================
# Main experiment
# ===========================================================================

def run_experiment():
    # -----------------------------------------------------------------------
    # Stage A parameters
    # -----------------------------------------------------------------------
    K_LIST_A = [2, 3, 5]
    T_LIST_A = [600, 1200, 2400]
    D_LIST_A = [1, 2, 4, 6, 12]
    GAP = 0.1
    N_MC_A = 500

    print("=" * 60)
    print("Stage A – Stationary restart cost")
    print("=" * 60)
    df_a = run_stage_a(K_LIST_A, T_LIST_A, D_LIST_A, GAP, N_MC_A)
    df_a.to_csv(os.path.join(RESULTS_DIR, "exp5_stationary.csv"), index=False)
    print(f"Saved exp5_stationary.csv  ({len(df_a)} rows)")
    _plot_stationary_regret(df_a, RESULTS_DIR)

    # -----------------------------------------------------------------------
    # Stage B parameters
    # -----------------------------------------------------------------------
    K_B = 2
    T_B = 1200
    D_LIST_B = [2, 4, 6, 12]
    # Gamma_T fractions: [1/d (→1), d//2, d]
    GAMMA_FRACS = [0.0, 0.5, 1.0]   # resolved per d below
    N_MC_B = 60   # fewer reps – Stage B has 5 algorithms × many configs

    print("\n" + "=" * 60)
    print("Stage B – Composition with embedded hard instances")
    print("=" * 60)
    df_b = run_stage_b(K_B, T_B, D_LIST_B, GAMMA_FRACS, N_MC_B)
    df_b.to_csv(os.path.join(RESULTS_DIR, "exp5_composition.csv"), index=False)
    print(f"Saved exp5_composition.csv  ({len(df_b)} rows)")

    if not df_b.empty:
        _plot_composition_regret(df_b, RESULTS_DIR)
        _plot_decomposition(df_b, RESULTS_DIR)
        _plot_benchmark_comparison(df_b, RESULTS_DIR)

    print("\nAll exp5 outputs saved to", RESULTS_DIR)


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    run_experiment()
