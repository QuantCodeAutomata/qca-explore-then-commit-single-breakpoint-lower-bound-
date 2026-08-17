import numpy as np
import pandas as pd


def compute_regret_decomposition(log: pd.DataFrame, breakpoint_round: int) -> dict:
    """Decompose regret into exploration and commitment phases.

    Rounds with 1-based index t <= breakpoint_round are classified as
    exploration; rounds with t > breakpoint_round are classified as commitment.

    Args:
        log:              DataFrame produced by run_simulation (1-based 't' column).
        breakpoint_round: last 1-based round index that belongs to the
                          exploration phase (i.e. the total number of
                          exploration rounds).

    Returns:
        dict with keys:
            exploration_regret  – total inst_regret during exploration rounds
            commitment_regret   – total inst_regret during commitment rounds
            total_regret        – total inst_regret across all rounds
    """
    exploration_mask = log["t"] <= breakpoint_round
    return {
        "exploration_regret": float(log.loc[exploration_mask, "inst_regret"].sum()),
        "commitment_regret": float(log.loc[~exploration_mask, "inst_regret"].sum()),
        "total_regret": float(log["inst_regret"].sum()),
    }


def verify_etc_theorem(K: int, T: int, m: int, log: pd.DataFrame) -> dict:
    """Verify ETC theorem on the hard instance.

    For the ETC hard instance with K arms, horizon T, and m pulls per arm:
        - Exploration rounds: t = 1, …, m*K  (m full round-robins)
        - Commitment rounds:  t = m*K+1, …, T

    Theorem predictions:
        exploration_regret == (K-1) * m
            (ETC earns 0 on each of the K-1 non-optimal pre-break arms, m times each)
        commitment_regret  == T - m*K
            (ETC commits to the wrong arm for all T-mK post-break rounds)
        total_regret       == T - m   (= (K-1)*m + (T-mK))

    Returns:
        dict with keys:
            exploration_regret  – measured exploration regret
            commitment_regret   – measured commitment regret
            total_regret        – measured total regret
            check_exploration   – bool: measured == (K-1)*m  (up to float tolerance)
            check_commitment    – bool: measured == T - m*K  (up to float tolerance)
            check_total         – bool: measured == T - m    (up to float tolerance)
    """
    decomp = compute_regret_decomposition(log, breakpoint_round=m * K)

    expl_reg = decomp["exploration_regret"]
    comm_reg = decomp["commitment_regret"]
    total_reg = decomp["total_regret"]

    return {
        "exploration_regret": expl_reg,
        "commitment_regret": comm_reg,
        "total_regret": total_reg,
        "check_exploration": bool(np.isclose(expl_reg, (K - 1) * m)),
        "check_commitment": bool(np.isclose(comm_reg, T - m * K)),
        "check_total": bool(np.isclose(total_reg, T - m)),
    }


def mc_summary(regrets: np.ndarray) -> dict:
    """Compute Monte Carlo summary statistics for an array of total regrets.

    Args:
        regrets: 1-D array of total-regret values, one per MC trial.

    Returns:
        dict with keys:
            mean      – sample mean
            std       – sample standard deviation (ddof=1)
            sem       – standard error of the mean
            ci95_lo   – lower bound of 95 % normal confidence interval
            ci95_hi   – upper bound of 95 % normal confidence interval
    """
    regrets = np.asarray(regrets, dtype=float)
    n = regrets.size
    mean = float(np.mean(regrets))
    std = float(np.std(regrets, ddof=1))
    sem = std / float(np.sqrt(n))
    return {
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci95_lo": mean - 1.96 * sem,
        "ci95_hi": mean + 1.96 * sem,
    }
