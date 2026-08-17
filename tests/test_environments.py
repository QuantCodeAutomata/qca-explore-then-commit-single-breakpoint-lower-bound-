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


# ---------------------------------------------------------------------------
# ETC hard instance
# ---------------------------------------------------------------------------

def test_etc_instance_shape():
    """Reward matrix has correct shape T x K."""
    for K, T, m in [(2, 20, 3), (3, 100, 5), (5, 500, 10)]:
        rewards = make_etc_hard_instance(K=K, T=T, m=m)
        assert rewards.shape == (T, K), (
            f'Expected shape ({T}, {K}), got {rewards.shape}'
        )


def test_etc_instance_prebreak_rewards():
    """Pre-break rounds (t < K*m): only arm K-1 pays 1, all others pay 0."""
    K, T, m = 3, 90, 5
    rewards = make_etc_hard_instance(K=K, T=T, m=m)
    breakpoint = K * m
    pre = rewards[:breakpoint]
    # Column K-1 is all-ones pre-break
    np.testing.assert_array_equal(
        pre[:, K - 1], np.ones(breakpoint),
        err_msg='Arm K-1 should pay 1 in every pre-break round',
    )
    # All other columns are all-zeros pre-break
    for k in range(K - 1):
        np.testing.assert_array_equal(
            pre[:, k], np.zeros(breakpoint),
            err_msg=f'Arm {k} should pay 0 in every pre-break round',
        )


def test_etc_instance_postbreak_rewards():
    """Post-break rounds (t >= K*m): only arm 0 pays 1, all others pay 0."""
    K, T, m = 3, 90, 5
    rewards = make_etc_hard_instance(K=K, T=T, m=m)
    breakpoint = K * m
    post = rewards[breakpoint:]
    n_post = T - breakpoint
    # Column 0 is all-ones post-break
    np.testing.assert_array_equal(
        post[:, 0], np.ones(n_post),
        err_msg='Arm 0 should pay 1 in every post-break round',
    )
    # All other columns are all-zeros post-break
    for k in range(1, K):
        np.testing.assert_array_equal(
            post[:, k], np.zeros(n_post),
            err_msg=f'Arm {k} should pay 0 in every post-break round',
        )


def test_etc_instance_breakpoint():
    """Breakpoint at index K*m: round K*m-1 is last pre-break, K*m is first post-break."""
    K, T, m = 4, 200, 6
    rewards = make_etc_hard_instance(K=K, T=T, m=m)
    breakpoint = K * m
    # Last pre-break round: arm K-1 pays 1
    assert rewards[breakpoint - 1, K - 1] == 1.0
    assert rewards[breakpoint - 1, 0] == 0.0
    # First post-break round: arm 0 pays 1
    assert rewards[breakpoint, 0] == 1.0
    assert rewards[breakpoint, K - 1] == 0.0


def test_etc_rewards_in_01():
    """All rewards are in [0, 1]."""
    K, T, m = 4, 120, 5
    rewards = make_etc_hard_instance(K=K, T=T, m=m)
    assert np.all(rewards >= 0.0), 'Rewards below 0 detected'
    assert np.all(rewards <= 1.0), 'Rewards above 1 detected'


# ---------------------------------------------------------------------------
# Epsilon-Greedy Instance 1
# ---------------------------------------------------------------------------

def test_egreedy_instance1_shape():
    """Reward matrix has correct shape T x K."""
    for K, T in [(2, 50), (3, 100), (5, 200)]:
        rewards = make_egreedy_instance1(K=K, T=T)
        assert rewards.shape == (T, K), (
            f'Expected shape ({T}, {K}), got {rewards.shape}'
        )


def test_egreedy_instance1_phase1():
    """First K rounds (phase 1): arm 0 pays 1, all others pay 0."""
    K, T = 3, 60
    rewards = make_egreedy_instance1(K=K, T=T)
    phase1 = rewards[:K]
    np.testing.assert_array_equal(
        phase1[:, 0], np.ones(K),
        err_msg='Arm 0 should pay 1 in phase 1 (first K rounds)',
    )
    for k in range(1, K):
        np.testing.assert_array_equal(
            phase1[:, k], np.zeros(K),
            err_msg=f'Arm {k} should pay 0 in phase 1',
        )


def test_egreedy_instance1_phase2():
    """Rounds K..T-1 (phase 2): arm 1 pays 1, all others pay 0."""
    K, T = 3, 60
    rewards = make_egreedy_instance1(K=K, T=T)
    phase2 = rewards[K:]
    n_phase2 = T - K
    np.testing.assert_array_equal(
        phase2[:, 1], np.ones(n_phase2),
        err_msg='Arm 1 should pay 1 in phase 2',
    )
    for k in [0] + list(range(2, K)):
        np.testing.assert_array_equal(
            phase2[:, k], np.zeros(n_phase2),
            err_msg=f'Arm {k} should pay 0 in phase 2',
        )


# ---------------------------------------------------------------------------
# Epsilon-Greedy Instance 2
# ---------------------------------------------------------------------------

def test_egreedy_instance2_requires_even_T():
    """Instance 2 should work correctly with even T."""
    K, T = 3, 60
    rewards = make_egreedy_instance2(K=K, T=T)
    assert rewards.shape == (T, K)


def test_egreedy_instance2_phase1():
    """First half (t < T//2): arm 0 pays 0.5, all others pay 0."""
    K, T = 3, 60
    rewards = make_egreedy_instance2(K=K, T=T)
    half = T // 2
    phase1 = rewards[:half]
    np.testing.assert_array_almost_equal(
        phase1[:, 0], np.full(half, 0.5),
        err_msg='Arm 0 should pay 0.5 in phase 1 of Instance 2',
    )
    for k in range(1, K):
        np.testing.assert_array_equal(
            phase1[:, k], np.zeros(half),
            err_msg=f'Arm {k} should pay 0 in phase 1 of Instance 2',
        )


def test_egreedy_instance2_phase2():
    """Second half (t >= T//2): arm 0 pays 0.5, arm 1 pays 1, others pay 0."""
    K, T = 3, 60
    rewards = make_egreedy_instance2(K=K, T=T)
    half = T // 2
    phase2 = rewards[half:]
    n_phase2 = T - half
    np.testing.assert_array_almost_equal(
        phase2[:, 0], np.full(n_phase2, 0.5),
        err_msg='Arm 0 should pay 0.5 in phase 2 of Instance 2',
    )
    np.testing.assert_array_equal(
        phase2[:, 1], np.ones(n_phase2),
        err_msg='Arm 1 should pay 1 in phase 2 of Instance 2',
    )
    for k in range(2, K):
        np.testing.assert_array_equal(
            phase2[:, k], np.zeros(n_phase2),
            err_msg=f'Arm {k} should pay 0 in phase 2 of Instance 2',
        )


# ---------------------------------------------------------------------------
# UCB hard instance
# ---------------------------------------------------------------------------

def test_ucb_instance_prebreak():
    """UCB instance: all rewards are 0 before the breakpoint at K*c."""
    K, T, c, Delta = 3, 200, 10, 0.5
    rewards = make_ucb_hard_instance(K=K, T=T, c=c, Delta=Delta)
    breakpoint = K * c
    pre = rewards[:breakpoint]
    np.testing.assert_array_equal(
        pre, np.zeros((breakpoint, K)),
        err_msg='All rewards should be 0 in pre-break rounds of UCB instance',
    )


def test_ucb_instance_postbreak():
    """UCB instance: arm 0 pays 1, all others pay Delta, after breakpoint K*c."""
    K, T, c, Delta = 3, 200, 10, 0.5
    rewards = make_ucb_hard_instance(K=K, T=T, c=c, Delta=Delta)
    breakpoint = K * c
    post = rewards[breakpoint:]
    n_post = T - breakpoint
    np.testing.assert_array_equal(
        post[:, 0], np.ones(n_post),
        err_msg='Arm 0 should pay 1 in every post-break round',
    )
    for k in range(1, K):
        np.testing.assert_array_almost_equal(
            post[:, k], np.full(n_post, Delta),
            err_msg=f'Arm {k} should pay Delta={Delta} in every post-break round',
        )


# ---------------------------------------------------------------------------
# Stationary instance
# ---------------------------------------------------------------------------

def test_stationary_instance_shape():
    """Reward matrix has correct shape T x K."""
    K, T, gap = 4, 300, 0.1
    rewards = make_stationary_instance(K=K, T=T, gap=gap, seed=0)
    assert rewards.shape == (T, K), (
        f'Expected shape ({T}, {K}), got {rewards.shape}'
    )


def test_stationary_instance_arm0_best():
    """Arm 0 is statistically best: its empirical mean over T rounds ≈ 0.5 + gap."""
    K, T, gap = 3, 5000, 0.15
    rewards = make_stationary_instance(K=K, T=T, gap=gap, seed=42)
    arm0_mean = rewards[:, 0].mean()
    # Arm 0's mean should be close to 0.5 + gap
    assert abs(arm0_mean - (0.5 + gap)) < 0.05, (
        f'Expected arm 0 mean ≈ {0.5 + gap:.2f}, got {arm0_mean:.4f}'
    )
    # Arm 0 should have the highest empirical mean
    for k in range(1, K):
        assert arm0_mean > rewards[:, k].mean(), (
            f'Arm 0 should have the highest mean but arm {k} mean '
            f'{rewards[:, k].mean():.4f} >= arm 0 mean {arm0_mean:.4f}'
        )
