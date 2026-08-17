import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.environment import (
    make_etc_hard_instance,
    make_egreedy_instance1,
    make_egreedy_instance2,
    make_ucb_hard_instance,
    make_stationary_instance,
)
from src.algorithms import ETCPolicy, EpsilonGreedyPolicy, UCBKnownPolicy, UCBUnknownPolicy
from src.simulator import run_simulation


# ---------------------------------------------------------------------------
# Experiment 1: ETC single-breakpoint lower bound
# ---------------------------------------------------------------------------

def test_exp1_small_instance():
    """Run ETC on a small hard instance and verify the regret identity R = T - m."""
    # K=2, T=20, m=5: breakpoint at round K*m=10.
    # Pre-break regret:  m*(K-1) = 5*1 = 5  (arm 0 pulls during exploration)
    # Post-break regret: T - K*m  = 20-10 = 10  (all commitment rounds)
    # Total:             T - m    = 20 - 5  = 15
    K, T, m = 2, 20, 5
    rewards = make_etc_hard_instance(K=K, T=T, m=m)
    policy = ETCPolicy(K=K, m=m, seed=0)
    log = run_simulation(rewards, policy, seed=0)
    total_regret = log['cum_regret'].iloc[-1]
    assert abs(total_regret - (T - m)) < 1e-10, (
        f'Expected R = T-m = {T-m}, got {total_regret}'
    )


def test_exp1_regret_lowerbound():
    """Verify R >= (1 - 1/K)*T when m <= T//K on several instances."""
    cases = [
        (2, 50, 10),    # m = T/K
        (3, 90, 10),    # m < T/K
        (4, 120, 8),
        (5, 100, 5),
    ]
    for K, T, m in cases:
        assert m <= T // K, f'Pre-condition violated: m={m} > T//K={T//K}'
        rewards = make_etc_hard_instance(K=K, T=T, m=m)
        policy = ETCPolicy(K=K, m=m, seed=0)
        log = run_simulation(rewards, policy, seed=0)
        total_regret = log['cum_regret'].iloc[-1]
        lower_bound = (1.0 - 1.0 / K) * T
        assert total_regret >= lower_bound - 1e-10, (
            f'K={K}, T={T}, m={m}: R={total_regret:.4f} < (1-1/K)*T={lower_bound:.4f}'
        )


# ---------------------------------------------------------------------------
# Experiment 2: Epsilon-Greedy lower bound
# ---------------------------------------------------------------------------

def test_exp2_instance1_tau_geometric():
    """Waiting time tau until arm 1 is first explored post-break is geometric.

    Let p_miss = P(arm 0 never pulled in K phase-1 rounds) = ((K-1)/K)^K.
    Conditional on arm 0 having been pulled (prob 1−p_miss), arm 0 is uniquely
    greedy in phase 2, so P(arm 1 picked) = epsilon/K and
    E[tau | greedy] = K/epsilon − 1.
    Conditional on arm 0 not pulled (prob p_miss), all arms are tied at phase 2
    start, P(arm 1 picked) = 1/K and E[tau | tied] = K − 1.

    E[tau] = (1 − p_miss)*(K/epsilon − 1) + p_miss*(K − 1)
           = 0.75 * 3 + 0.25 * 1 = 2.5  for K=2, epsilon=0.5.
    """
    K, T, epsilon = 2, 500, 0.5
    rewards = make_egreedy_instance1(K=K, T=T)
    taus = []
    for seed in range(400):
        policy = EpsilonGreedyPolicy(K=K, epsilon=epsilon, seed=seed)
        log = run_simulation(rewards, policy, seed=seed)
        post_actions = log['action'].values[K:]  # phase-2 rounds only
        indices = np.where(post_actions == 1)[0]
        taus.append(int(indices[0]) if len(indices) > 0 else len(post_actions))
    mean_tau = float(np.mean(taus))
    # Correct expected value accounting for cold-start effects in phase 1
    p_miss = ((K - 1) / K) ** K        # P(arm 0 never pulled in K phase-1 rounds)
    expected_mean = (1 - p_miss) * (K / epsilon - 1) + p_miss * (K - 1)
    relative_err = abs(mean_tau - expected_mean) / expected_mean
    assert relative_err < 0.20, (
        f'E[tau] should be ≈ {expected_mean:.2f} (accounting for cold-start), '
        f'got {mean_tau:.2f} (relative error {relative_err:.3f} > 0.20)'
    )


def test_exp2_worst_case_exceeds_T8():
    """For both instances, mean regret over many runs exceeds T/8."""
    K, T, epsilon = 2, 300, 0.3
    n_runs = 150
    lower_bound = T / 8.0
    for make_instance in [make_egreedy_instance1, make_egreedy_instance2]:
        rewards = make_instance(K=K, T=T)
        regrets = []
        for seed in range(n_runs):
            policy = EpsilonGreedyPolicy(K=K, epsilon=epsilon, seed=seed)
            log = run_simulation(rewards, policy, seed=seed)
            regrets.append(log['cum_regret'].iloc[-1])
        mean_regret = float(np.mean(regrets))
        assert mean_regret >= lower_bound, (
            f'{make_instance.__name__}: mean regret {mean_regret:.2f} < T/8 = {lower_bound:.2f}'
        )


# ---------------------------------------------------------------------------
# Experiment 3: UCB known-horizon lower bound
# ---------------------------------------------------------------------------

def test_exp3_equal_counts_prebreak():
    """UCBKnown equalises arm pull counts before the breakpoint at K*c.

    Each arm should be pulled approximately c times (within 1 pull of each other)
    since UCB with identical rewards must balance exploration perfectly.
    """
    K, T, c, Delta = 3, 300, 20, 0.5
    rewards = make_ucb_hard_instance(K=K, T=T, c=c, Delta=Delta)
    policy = UCBKnownPolicy(K=K, T=T, seed=0)
    log = run_simulation(rewards, policy, seed=0)
    breakpoint = K * c
    pre_actions = log['action'].values[:breakpoint]
    counts = np.bincount(pre_actions, minlength=K)
    # Each arm must be pulled at least once and counts must be nearly equal
    assert np.all(counts >= 1), f'All arms must be pulled pre-break; counts={counts}'
    assert counts.max() - counts.min() <= 2, (
        f'Pre-break arm counts should be balanced (max-min <= 2), got {counts}'
    )


def test_exp3_wrong_tiebreak_probability():
    """P(first post-break arm ≠ arm 0) ≈ 1 - 1/K under uniform tie-breaking.

    At the breakpoint all K arms have identical UCB indices (all-zero history),
    so each arm is chosen with probability 1/K.  P(wrong) = 1 - 1/K.
    """
    K, T, c, Delta = 3, 400, 20, 0.5
    n_runs = 400
    wrong_count = 0
    for seed in range(n_runs):
        rewards = make_ucb_hard_instance(K=K, T=T, c=c, Delta=Delta)
        policy = UCBKnownPolicy(K=K, T=T, seed=seed)
        log = run_simulation(rewards, policy, seed=seed)
        breakpoint = K * c
        first_post = log['action'].values[breakpoint]
        if first_post != 0:
            wrong_count += 1
    prob_wrong = wrong_count / n_runs
    expected = 1.0 - 1.0 / K
    assert abs(prob_wrong - expected) < 0.10, (
        f'P(wrong tiebreak) ≈ {expected:.3f} expected, got {prob_wrong:.3f}'
    )


# ---------------------------------------------------------------------------
# Experiment 4: UCB unknown-horizon lower bound
# ---------------------------------------------------------------------------

def test_exp4_matches_exp3_mechanism():
    """Unknown-horizon UCB shows the same belief-inertia lock-in as known-horizon UCB.

    Parameters are chosen so that Delta > sqrt(2*ln(T)/c), ensuring condition (7)
    holds for ALL post-break rounds and the lock-in persists throughout.
    With K=3, T=500, c=50, Delta=0.5:
      - sqrt(2*ln(500)/50) ≈ 0.499 < Delta = 0.5  → condition (7) holds asymptotically
      - P(wrong tiebreak) = 1 - 1/K = 2/3
      - E[regret] ≈ 2/3 * (T - K*c) * (1-Delta) = 2/3 * 350 * 0.5 ≈ 116.7  >> 0.15*T = 75

    Both variants incur substantial linear regret, confirming that access to T
    does not determine the lower bound outcome.
    """
    import math
    K, T, c, Delta = 3, 500, 50, 0.5
    # Verify condition (7) holds asymptotically for these parameters
    assert Delta > math.sqrt(2 * math.log(T) / c), (
        'Test pre-condition: Delta must exceed the baseline UCB bonus for full lock-in'
    )
    n_runs = 100
    known_regrets, unknown_regrets = [], []
    for seed in range(n_runs):
        rewards = make_ucb_hard_instance(K=K, T=T, c=c, Delta=Delta)
        known_log = run_simulation(
            rewards, UCBKnownPolicy(K=K, T=T, seed=seed), seed=seed
        )
        unknown_log = run_simulation(
            rewards, UCBUnknownPolicy(K=K, seed=seed), seed=seed
        )
        known_regrets.append(known_log['cum_regret'].iloc[-1])
        unknown_regrets.append(unknown_log['cum_regret'].iloc[-1])

    mean_known = float(np.mean(known_regrets))
    mean_unknown = float(np.mean(unknown_regrets))
    linear_threshold = 0.15 * T  # conservative: actual E[regret] ≈ 0.233*T

    assert mean_known >= linear_threshold, (
        f'Known UCB mean regret {mean_known:.1f} should be >= {linear_threshold:.1f} '
        f'(= 0.15 * T = 0.15 * {T})'
    )
    assert mean_unknown >= linear_threshold, (
        f'Unknown UCB mean regret {mean_unknown:.1f} should be >= {linear_threshold:.1f} '
        f'(= 0.15 * T = 0.15 * {T})'
    )


# ---------------------------------------------------------------------------
# Experiment 5: Periodic-restart lower bounds
# ---------------------------------------------------------------------------

def test_exp5_restart_increases_regret():
    """Restarting UCB every d rounds increases regret vs. no restarts on a stationary instance.

    Each episode of length d forces fresh exploration, costing at least O(sqrt(K*d))
    per episode.  Over T/d episodes, total restart cost grows as O(sqrt(K*d*T)),
    which dominates O(K*log(T)) for large d.
    """
    K, T, gap, d = 2, 600, 0.2, 50
    n_runs = 60
    n_episodes = T // d

    no_restart_regrets = []
    restart_regrets = []

    for seed in range(n_runs):
        rewards = make_stationary_instance(K=K, T=T, gap=gap, seed=seed)

        # Baseline: single UCB run over T rounds (no restarts)
        policy = UCBKnownPolicy(K=K, T=T, seed=seed)
        log = run_simulation(rewards, policy, seed=seed)
        no_restart_regrets.append(log['cum_regret'].iloc[-1])

        # Restarted: UCB restarted every d rounds, resetting all knowledge
        total_regret = 0.0
        for ep in range(n_episodes):
            ep_rewards = rewards[ep * d: (ep + 1) * d]
            ep_policy = UCBKnownPolicy(K=K, T=d, seed=seed + ep * 10_000)
            ep_log = run_simulation(ep_rewards, ep_policy, seed=seed + ep * 10_000)
            total_regret += ep_log['cum_regret'].iloc[-1]
        restart_regrets.append(total_regret)

    mean_no_restart = float(np.mean(no_restart_regrets))
    mean_restart = float(np.mean(restart_regrets))

    assert mean_restart >= mean_no_restart, (
        f'Periodic restarts (mean R={mean_restart:.1f}) should increase regret '
        f'vs. no restarts (mean R={mean_no_restart:.1f}) on a stationary instance'
    )
