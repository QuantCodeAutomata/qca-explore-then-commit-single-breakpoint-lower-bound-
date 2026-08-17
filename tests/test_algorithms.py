import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import math
import numpy as np
import pytest
from src.algorithms import ETCPolicy, EpsilonGreedyPolicy, UCBKnownPolicy, UCBUnknownPolicy


# ---------------------------------------------------------------------------
# ETCPolicy
# ---------------------------------------------------------------------------

def test_etc_exploration_count():
    """ETC pulls each arm exactly m times during exploration."""
    K, m = 3, 5
    policy = ETCPolicy(K=K, m=m, seed=0)
    actions_in_exploration = []
    for t in range(K * m):
        assert policy.phase == 'exploration'
        a = policy.select_action()
        policy.update(a, reward=0.0)
        actions_in_exploration.append(a)
    counts = np.bincount(actions_in_exploration, minlength=K)
    assert np.all(counts == m), (
        f'Expected each arm pulled {m} times, got {counts}'
    )


def test_etc_exploration_order():
    """ETC uses cyclic exploration order: 0, 1, ..., K-1, 0, 1, ..."""
    K, m = 4, 3
    policy = ETCPolicy(K=K, m=m, seed=0)
    actions = []
    for t in range(K * m):
        a = policy.select_action()
        policy.update(a, 0.0)
        actions.append(a)
    expected = [t % K for t in range(K * m)]
    assert actions == expected, (
        f'ETC should use cyclic exploration. Expected {expected}, got {actions}'
    )


def test_etc_commits_to_best_arm():
    """ETC commits to arm with highest empirical mean after exploration."""
    K, m = 3, 4
    policy = ETCPolicy(K=K, m=m, seed=0)
    # Give arm K-1 reward 1.0; all others get 0.0
    for t in range(K * m):
        a = policy.select_action()
        reward = 1.0 if a == K - 1 else 0.0
        policy.update(a, reward)
    # First commitment action must be arm K-1
    committed = policy.select_action()
    assert committed == K - 1, (
        f'Expected ETC to commit to arm {K-1} (mean=1.0), committed to arm {committed}'
    )


def test_etc_stays_committed():
    """After commitment, ETC always selects the same arm for all future rounds."""
    K, m = 3, 4
    policy = ETCPolicy(K=K, m=m, seed=0)
    for t in range(K * m):
        a = policy.select_action()
        reward = 1.0 if a == K - 1 else 0.0
        policy.update(a, reward)
    committed_arm = policy.select_action()
    policy.update(committed_arm, 0.0)
    for _ in range(20):
        a = policy.select_action()
        assert a == committed_arm, (
            f'ETC should stay committed to arm {committed_arm}, but picked arm {a}'
        )
        policy.update(a, 0.0)


def test_etc_phase_transition():
    """Phase changes from 'exploration' to 'commitment' after K*m rounds."""
    K, m = 3, 4
    policy = ETCPolicy(K=K, m=m, seed=0)
    for t in range(K * m):
        assert policy.phase == 'exploration', (
            f'Expected phase=exploration at step {t}, got {policy.phase}'
        )
        a = policy.select_action()
        policy.update(a, 0.0)
    assert policy.phase == 'commitment', (
        f'Expected phase=commitment after K*m={K*m} steps, got {policy.phase}'
    )


def test_etc_tie_breaking():
    """With all equal empirical means, ETC uses uniform random tie-breaking."""
    K, m = 4, 5
    committed = []
    for seed in range(200):
        policy = ETCPolicy(K=K, m=m, seed=seed)
        for t in range(K * m):
            a = policy.select_action()
            policy.update(a, 0.0)  # every arm gets reward 0 → all means equal
        committed.append(policy.select_action())
    counts = np.bincount(committed, minlength=K)
    expected_per_arm = len(committed) / K
    for k, c in enumerate(counts):
        assert abs(c - expected_per_arm) / expected_per_arm < 0.35, (
            f'Tie-breaking not uniform: arm {k} chosen {c} times '
            f'(expected ≈ {expected_per_arm:.0f}). Full counts: {counts}'
        )


def test_etc_edge_case_K2():
    """ETC works correctly with K=2."""
    K, m = 2, 6
    policy = ETCPolicy(K=K, m=m, seed=7)
    for t in range(K * m):
        a = policy.select_action()
        # Arm 0 gets reward 1, arm 1 gets reward 0
        policy.update(a, 1.0 if a == 0 else 0.0)
    assert policy.phase == 'commitment'
    assert policy.select_action() == 0, 'With K=2, ETC should commit to arm 0 (mean=1)'


# ---------------------------------------------------------------------------
# EpsilonGreedyPolicy
# ---------------------------------------------------------------------------

def test_egreedy_exploration_prob():
    """Empirical exploration rate approximates epsilon over many rounds."""
    K, T, epsilon = 3, 10_000, 0.2
    policy = EpsilonGreedyPolicy(K=K, epsilon=epsilon, seed=42)
    explore_count = 0
    for _ in range(T):
        policy.select_action()
        if policy.is_exploring:
            explore_count += 1
        policy.update(0, 0.0)  # reward doesn't matter for this rate test
    rate = explore_count / T
    assert abs(rate - epsilon) < 0.02, (
        f'Expected exploration rate ≈ {epsilon}, got {rate:.4f}'
    )


def test_egreedy_exploits_best_arm():
    """After many pulls, epsilon-greedy mostly exploits the best arm."""
    K, T, epsilon = 3, 5_000, 0.1
    policy = EpsilonGreedyPolicy(K=K, epsilon=epsilon, seed=42)
    arm0_count_second_half = 0
    half = T // 2
    for t in range(T):
        a = policy.select_action()
        reward = 1.0 if a == 0 else 0.0  # arm 0 is the best
        policy.update(a, reward)
        if t >= half:
            arm0_count_second_half += (a == 0)
    rate = arm0_count_second_half / half
    # In the second half, should exploit arm 0 at rate ≥ (1-epsilon)
    assert rate > 1 - epsilon - 0.05, (
        f'Expected arm 0 exploitation rate > {1-epsilon-0.05:.2f}, got {rate:.4f}'
    )


def test_egreedy_edge_case_epsilon0():
    """With epsilon=0, policy is pure greedy (no exploration after first pull)."""
    K = 3
    policy = EpsilonGreedyPolicy(K=K, epsilon=0.0, seed=0)
    # Seed the policy: pull arm 1 first with reward 1.0 so it becomes greedy
    a0 = policy.select_action()
    policy.update(a0, 1.0)
    # All subsequent pulls should go to the arm with highest reward seen so far
    for _ in range(20):
        a = policy.select_action()
        assert not policy.is_exploring, 'epsilon=0 should never explore'
        policy.update(a, 0.0)


def test_egreedy_edge_case_epsilon1():
    """With epsilon=1, policy is pure random (always explores)."""
    K, T = 3, 500
    policy = EpsilonGreedyPolicy(K=K, epsilon=1.0, seed=0)
    for _ in range(T):
        policy.select_action()
        assert policy.is_exploring, 'epsilon=1 should always explore'
        policy.update(0, 0.0)


# ---------------------------------------------------------------------------
# UCBKnownPolicy
# ---------------------------------------------------------------------------

def test_ucb_known_explores_all_arms_first():
    """UCBKnown pulls each arm exactly once before revisiting any arm."""
    K, T = 4, 1000
    policy = UCBKnownPolicy(K=K, T=T, seed=0)
    first_K_actions = []
    for t in range(K):
        a = policy.select_action()
        policy.update(a, 0.0)
        first_K_actions.append(a)
    assert sorted(first_K_actions) == list(range(K)), (
        f'UCBKnown should explore all arms first. Got {first_K_actions}'
    )


def test_ucb_known_index_formula():
    """UCBKnown uses index xhat_k + sqrt(2*ln(T)/n_k)."""
    K, T = 2, 1000
    policy = UCBKnownPolicy(K=K, T=T, seed=0)

    # Round 1: pull whichever arm is first, give reward 1.0
    a1 = policy.select_action()
    policy.update(a1, 1.0)

    # Round 2: pull the remaining arm, give reward 0.0
    a2 = policy.select_action()
    assert a2 != a1, 'Second pull must be the unexplored arm'
    policy.update(a2, 0.0)

    # Round 3: n[a1]=1 xhat[a1]=1.0, n[a2]=1 xhat[a2]=0.0.
    # Bonuses equal, so higher mean wins → pick a1.
    a3 = policy.select_action()
    assert a3 == a1, (
        f'Round 3: equal bonuses, higher mean arm {a1} should be chosen, got {a3}'
    )
    policy.update(a3, 1.0)  # n[a1]=2, xhat[a1]=1.0

    # Round 4: n[a1]=2, n[a2]=1.
    # UCB(a1) = 1.0 + sqrt(2*ln(1000)/2) ≈ 3.629
    # UCB(a2) = 0.0 + sqrt(2*ln(1000)/1) ≈ 3.717
    # The larger exploration bonus on a2 should win → pick a2.
    a4 = policy.select_action()
    ucb_a1 = 1.0 + math.sqrt(2 * math.log(T) / 2)
    ucb_a2 = 0.0 + math.sqrt(2 * math.log(T) / 1)
    assert ucb_a2 > ucb_a1, 'Test pre-condition: UCB(a2) must exceed UCB(a1)'
    assert a4 == a2, (
        f'Round 4: larger exploration bonus should select arm {a2} '
        f'(UCB={ucb_a2:.4f} > {ucb_a1:.4f}), but got arm {a4}'
    )


# ---------------------------------------------------------------------------
# UCBUnknownPolicy
# ---------------------------------------------------------------------------

def test_ucb_unknown_uses_time_varying_bonus():
    """UCBUnknown uses sqrt(2*ln(t)/n_k), not sqrt(2*ln(T)/n_k).

    At step 4, after identical 3-step histories, Known (T=1000) and Unknown
    must select different arms because their exploration bonuses differ greatly.

    UCBUnknownPolicy.select_action requires the 1-based round index t.
    """
    K, T = 2, 1000
    known = UCBKnownPolicy(K=K, T=T, seed=0)
    unknown = UCBUnknownPolicy(K=K, seed=0)

    # ---- t=1: both pull the first unexplored arm; reward 1.0 ----
    a1_k = known.select_action()
    known.update(a1_k, 1.0)
    a1_u = unknown.select_action(1)
    unknown.update(a1_u, 1.0)
    assert a1_k == a1_u, 'Both policies (same seed) must choose the same first arm'

    # ---- t=2: both pull the remaining unexplored arm; reward 0.0 ----
    a2_k = known.select_action()
    known.update(a2_k, 0.0)
    a2_u = unknown.select_action(2)
    unknown.update(a2_u, 0.0)
    assert a2_k == a2_u and a2_k != a1_k, 'Second pull must be the unexplored arm'

    # ---- t=3: equal n, higher mean on a1 → both pick a1 ----
    # UCBKnown : bonus = sqrt(2*ln(T)/1)   same for both → higher mean wins
    # UCBUnknown: bonus = sqrt(2*ln(3)/1)  same for both → higher mean wins
    a3_k = known.select_action()
    known.update(a3_k, 1.0)
    a3_u = unknown.select_action(3)
    unknown.update(a3_u, 1.0)
    assert a3_k == a1_k, 'Known: round 3 should pick the arm with mean 1.0'
    assert a3_u == a1_u, 'Unknown: round 3 should pick the arm with mean 1.0'

    # After t=3: n[a1]=2, xhat[a1]=1.0 | n[a2]=1, xhat[a2]=0.0.
    # ---- t=4: formulas diverge ----
    #   UCBKnown(a1) = 1.0 + sqrt(2*ln(1000)/2) ≈ 3.629
    #   UCBKnown(a2) = 0.0 + sqrt(2*ln(1000)/1) ≈ 3.717  → Known picks a2
    #
    #   UCBUnknown(a1) at t=4 = 1.0 + sqrt(2*ln(4)/2) ≈ 2.177
    #   UCBUnknown(a2) at t=4 = 0.0 + sqrt(2*ln(4)/1) ≈ 1.665  → Unknown picks a1
    ucb_known_a1 = 1.0 + math.sqrt(2 * math.log(T) / 2)
    ucb_known_a2 = 0.0 + math.sqrt(2 * math.log(T) / 1)
    ucb_unknown_a1 = 1.0 + math.sqrt(2 * math.log(4) / 2)
    ucb_unknown_a2 = 0.0 + math.sqrt(2 * math.log(4) / 1)
    assert ucb_known_a2 > ucb_known_a1, 'Test pre-condition: Known should prefer a2'
    assert ucb_unknown_a1 > ucb_unknown_a2, 'Test pre-condition: Unknown should prefer a1'

    known_next = known.select_action()
    unknown_next = unknown.select_action(4)

    assert known_next == a2_k, (
        f'Known UCB (T={T}) should pick arm {a2_k} at t=4 '
        f'(UCB={ucb_known_a2:.4f} > {ucb_known_a1:.4f}), got arm {known_next}'
    )
    assert unknown_next == a1_u, (
        f'Unknown UCB should pick arm {a1_u} at t=4 '
        f'(UCB={ucb_unknown_a1:.4f} > {ucb_unknown_a2:.4f}), got arm {unknown_next}'
    )
    assert known_next != unknown_next, (
        'Known and Unknown UCB must choose different arms at t=4 when T >> t'
    )


# ---------------------------------------------------------------------------
# Integration: ETC on its hard instance
# ---------------------------------------------------------------------------

def test_etc_regret_equals_Tm():
    """On ETC hard instance, total regret equals T-m exactly."""
    from src.environment import make_etc_hard_instance
    from src.simulator import run_simulation

    K, T, m = 3, 100, 5
    rewards = make_etc_hard_instance(K=K, T=T, m=m)
    policy = ETCPolicy(K=K, m=m, seed=0)
    log = run_simulation(rewards, policy, seed=0)
    total_regret = log['cum_regret'].iloc[-1]
    expected = T - m
    assert abs(total_regret - expected) < 1e-10, (
        f'Expected total regret = T-m = {expected}, got {total_regret}'
    )


# ---------------------------------------------------------------------------
# UCB condition (7)
# ---------------------------------------------------------------------------

def test_ucb_condition7_positive():
    """Condition (7) holds at the first post-break step (x=1) on valid theorem instances.

    The exact condition per x is (from simulator.check_ucb_condition7):
        Delta * x/(c+x) + sqrt(2*ln(T)/(c+x)) > sqrt(2*ln(T)/c)

    At x=1 this reduces to checking that the wrong arm's post-break UCB index
    (Delta reward + shrinking bonus) exceeds the correct arm's frozen UCB index,
    which initiates the lock-in cascade proved in the theorem.
    """
    from src.simulator import check_ucb_condition7

    # Each tuple: (K, T, c, Delta) – theorem instances where lock-in initiates
    test_cases = [
        (3, 300, 20, 0.5),
        (2, 500, 30, 0.4),
        (4, 400, 15, 0.6),
    ]
    for K, T, c, Delta in test_cases:
        # Basic parameter validity
        assert 0.0 < Delta < 1.0, f'Delta must be in (0, 1), got {Delta}'
        assert c >= 1, f'c must be at least 1, got {c}'
        assert T > K * c, f'T={T} must exceed K*c={K*c} to have post-break rounds'

        result = check_ucb_condition7(c=c, Delta=Delta, T=T, K=K)
        lhs_x1 = Delta / (c + 1) + math.sqrt(2.0 * math.log(T) / (c + 1))
        rhs = math.sqrt(2.0 * math.log(T) / c)
        assert result[0], (
            f'Condition (7) must hold at x=1 for K={K}, T={T}, c={c}, Delta={Delta}: '
            f'lhs={lhs_x1:.4f} must exceed rhs={rhs:.4f}'
        )
