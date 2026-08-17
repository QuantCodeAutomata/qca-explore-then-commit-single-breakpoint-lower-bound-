import numpy as np
import pandas as pd
from typing import Union

from src.algorithms import ETCPolicy, EpsilonGreedyPolicy, UCBKnownPolicy, UCBUnknownPolicy

Policy = Union[ETCPolicy, EpsilonGreedyPolicy, UCBKnownPolicy, UCBUnknownPolicy]


def run_simulation(
    rewards: np.ndarray,  # shape (T, K)
    policy: Policy,
    seed: int = 0,
) -> pd.DataFrame:
    """Run one episode of a bandit simulation.

    The rewards matrix is treated as a deterministic table: rewards[t, k] is
    the realised reward for pulling arm k at round t (0-indexed internally).

    Returns DataFrame with columns:
        t              – 1-based round index
        action         – arm pulled
        reward         – realised reward
        oracle_reward  – max_k rewards[t, k]  (best arm's reward at round t)
        inst_regret    – oracle_reward - reward
        cum_regret     – cumulative inst_regret up to and including round t
        phase          – action-time phase string
        counts_k       – pull count of arm k  (post-update)
        means_k        – empirical mean of arm k  (post-update)
        committed_arm  – ETCPolicy only: committed arm (None during exploration)
        is_exploring   – EpsilonGreedyPolicy only: True if round was exploratory
    """
    T, K = rewards.shape
    policy.reset()

    records = []
    cum_reg = 0.0

    for i in range(T):
        t = i + 1  # 1-based round index

        oracle_reward = float(rewards[i].max())

        # --- action selection --------------------------------------------
        if isinstance(policy, UCBUnknownPolicy):
            action = policy.select_action(t)
        else:
            action = policy.select_action()

        reward = float(rewards[i, action])
        inst_regret = oracle_reward - reward
        cum_reg += inst_regret

        # --- capture state AFTER select_action, BEFORE update -----------
        if isinstance(policy, ETCPolicy):
            phase = policy.phase
        elif isinstance(policy, EpsilonGreedyPolicy):
            phase = "exploration" if policy.is_exploring else "exploitation"
        else:
            phase = "exploration"

        policy_extras: dict = {}
        if isinstance(policy, ETCPolicy):
            policy_extras["committed_arm"] = policy.committed_arm
        elif isinstance(policy, EpsilonGreedyPolicy):
            policy_extras["is_exploring"] = policy.is_exploring

        # --- update policy state -----------------------------------------
        policy.update(action, reward)

        # --- build record (counts/means are post-update) -----------------
        record: dict = {
            "t": t,
            "action": action,
            "reward": reward,
            "oracle_reward": oracle_reward,
            "inst_regret": inst_regret,
            "cum_regret": cum_reg,
            "phase": phase,
        }
        for k in range(K):
            record[f"counts_{k}"] = int(policy.n_k[k])
            record[f"means_{k}"] = float(policy.mean_k[k])
        record.update(policy_extras)

        records.append(record)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# UCB parameter helpers
# ---------------------------------------------------------------------------


def compute_ucb_params(K: int, T: int) -> dict:
    """Compute alpha, admissible c interval, optimal c, and Delta for UCB theorem.

    Derivation follows the UCB lower-bound proof:
        alpha  = sqrt(2*ln(T))
        c_lo   = ((T*alpha)/(2*K))^(2/3)
        c_hi   = ((T*alpha)/K)^(2/3)
        c      = argmax_{integer c in admissible set} (T-K*c)*(1 - alpha/sqrt(c))
        Delta  = alpha / sqrt(c)

    The admissible set is restricted to integers where:
        - c_lo <= c <= c_hi
        - K*c < T            (at least one post-break round)
        - c > alpha^2        (so 1 - alpha/sqrt(c) > 0)

    Returns:
        dict with keys: alpha, c_lo, c_hi, c, Delta
    """
    alpha = float(np.sqrt(2.0 * np.log(T)))

    c_lo = float(((T * alpha) / (2.0 * K)) ** (2.0 / 3.0))
    c_hi = float(((T * alpha) / K) ** (2.0 / 3.0))

    # Build candidate integer grid
    c_int_lo = max(1, int(np.floor(c_lo)))
    c_int_hi = max(c_int_lo, int(np.ceil(c_hi)))
    candidates = np.arange(c_int_lo, c_int_hi + 1)

    # Restrict to admissible integers
    admissible = candidates[
        (K * candidates < T) & (candidates > alpha ** 2)
    ]

    if admissible.size == 0:
        # Relax the alpha^2 guard; keep only the feasibility constraint
        admissible = candidates[K * candidates < T]

    if admissible.size == 0:
        # Last resort: use ceiling of c_lo
        c_opt = max(1, int(np.ceil(c_lo)))
    else:
        objectives = (T - K * admissible) * (1.0 - alpha / np.sqrt(admissible))
        c_opt = int(admissible[int(np.argmax(objectives))])

    delta = float(alpha / np.sqrt(c_opt))

    return {
        "alpha": alpha,
        "c_lo": c_lo,
        "c_hi": c_hi,
        "c": c_opt,
        "Delta": delta,
    }


def check_ucb_condition7(c: int, Delta: float, T: int, K: int) -> np.ndarray:
    """Check UCB proof condition (7) for all x = 1, …, T-Kc.

    Condition per x:
        Delta * x/(c+x) + sqrt(2*ln(T)/(c+x)) > sqrt(2*ln(T)/c)

    Args:
        c:     pre-break pulls per arm
        Delta: sub-optimal arm reward post-break
        T:     total horizon
        K:     number of arms

    Returns:
        Boolean array of length T - K*c.
    """
    n_post = T - K * c
    x = np.arange(1, n_post + 1, dtype=float)
    lhs = Delta * x / (c + x) + np.sqrt(2.0 * np.log(T) / (c + x))
    rhs = float(np.sqrt(2.0 * np.log(T) / c))
    return lhs > rhs


def check_ucb_unknown_condition(c: int, Delta: float, T: int, K: int) -> np.ndarray:
    """Check unknown-horizon UCB condition for each post-break round.

    For x = 1, …, T-Kc the post-break round index is t = K*c + x.
    Condition per x:
        Delta * x/(c+x) + sqrt(2*ln(t)/(c+x)) >= sqrt(2*ln(t)/c)

    Args:
        c:     pre-break pulls per arm
        Delta: sub-optimal arm reward post-break
        T:     total horizon
        K:     number of arms

    Returns:
        Boolean array of length T - K*c.
    """
    n_post = T - K * c
    x = np.arange(1, n_post + 1, dtype=float)
    t = K * c + x  # 1-based round at each post-break step
    lhs = Delta * x / (c + x) + np.sqrt(2.0 * np.log(t) / (c + x))
    rhs = np.sqrt(2.0 * np.log(t) / c)
    return lhs >= rhs
