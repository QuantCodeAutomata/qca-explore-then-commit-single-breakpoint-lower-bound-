# Custom — Context7 found no library equivalent for theorem-specific bandit environments
import numpy as np
from typing import Optional


def make_etc_hard_instance(K: int, T: int, m: int) -> np.ndarray:
    """Create T×K reward matrix for ETC lower-bound theorem instance.

    Pre-break (t=0..mK-1): reward[t,k]=1 if k==K-1 else 0.
    Post-break (t=mK..T-1): reward[t,k]=1 if k==0 else 0.

    Args:
        K: number of arms (>=2)
        T: total horizon
        m: exploration budget per arm

    Returns:
        rewards: np.ndarray shape (T, K) with values in {0,1}
    """
    rewards = np.zeros((T, K), dtype=float)
    breakpoint = m * K
    # Pre-break: arm K-1 is uniquely optimal
    rewards[:breakpoint, K - 1] = 1.0
    # Post-break: arm 0 is uniquely optimal
    rewards[breakpoint:, 0] = 1.0
    return rewards


def make_egreedy_instance1(K: int, T: int) -> np.ndarray:
    """Instance 1 for epsilon-greedy lower bound.

    Rounds 0..K-1: reward vector (1,0,...,0) [arm 0 is best]
    Rounds K..T-1: reward vector (0,1,0,...,0) [arm 1 is best]
    """
    rewards = np.zeros((T, K), dtype=float)
    # First K rounds: arm 0 optimal
    rewards[:K, 0] = 1.0
    # Remaining rounds: arm 1 optimal
    rewards[K:, 1] = 1.0
    return rewards


def make_egreedy_instance2(K: int, T: int) -> np.ndarray:
    """Instance 2 for epsilon-greedy lower bound. T must be even.

    Rounds 0..T//2-1: reward vector (0.5,0,...,0)
    Rounds T//2..T-1: reward vector (0.5,1,0,...,0)
    """
    assert T % 2 == 0, "T must be even"
    rewards = np.zeros((T, K), dtype=float)
    half = T // 2
    # First half: arm 0 is the only rewarding arm with mean 0.5
    rewards[:half, 0] = 0.5
    # Second half: arm 1 becomes optimal (reward 1), arm 0 still pays 0.5
    rewards[half:, 0] = 0.5
    rewards[half:, 1] = 1.0
    return rewards


def make_ucb_hard_instance(K: int, T: int, c: int, Delta: float) -> np.ndarray:
    """UCB lower-bound theorem instance.

    Rounds 0..Kc-1: all arms pay 0.
    Rounds Kc..T-1: arm 0 pays 1, others pay Delta.
    """
    rewards = np.zeros((T, K), dtype=float)
    breakpoint = K * c
    # Post-break: arm 0 is uniquely optimal
    rewards[breakpoint:, 0] = 1.0
    # Sub-optimal arms pay Delta (strictly less than arm 0)
    rewards[breakpoint:, 1:] = Delta
    return rewards


def make_stationary_instance(K: int, T: int, gap: float = 0.1, seed: int = 0) -> np.ndarray:
    """Stationary Bernoulli-like instance for restart cost experiments.

    Arm 0 has mean 0.5+gap, others have mean 0.5.
    Returns deterministic rewards sampled once from Bernoulli means.
    """
    rng = np.random.default_rng(seed)
    means = np.full(K, 0.5)
    means[0] = 0.5 + gap
    # Sample a fixed T×K Bernoulli reward table
    rewards = (rng.random((T, K)) < means[np.newaxis, :]).astype(float)
    return rewards


def make_segmented_instance(
    K: int,
    T: int,
    d: int,
    Gamma_T: int,
    base_algo: str,
    seed: int = 0,
    m: Optional[int] = None,
    epsilon: float = 0.1,
) -> np.ndarray:
    """Segmented non-stationary instance embedding hard sub-instances.

    Divides T into d equal segments of length L=T//d.
    Places Gamma_T hard sub-instances (one-breakpoint) in the first Gamma_T segments.
    Remaining segments use stationary instances.

    Args:
        K: number of arms
        T: total horizon
        d: number of segments
        Gamma_T: number of segments containing hard sub-instances
        base_algo: 'etc', 'egreedy', 'ucb_known', or 'ucb_unknown'
        seed: master RNG seed for reproducibility
        m: exploration budget per arm (used by 'etc'; defaults to L//(2*K))
        epsilon: exploration rate (informational; governs hard-instance calibration)
    """
    L = T // d
    rng = np.random.default_rng(seed)
    rewards = np.zeros((T, K), dtype=float)

    for seg in range(d):
        t_start = seg * L
        t_end = t_start + L
        seg_seed = int(rng.integers(0, 2 ** 31))

        if seg < Gamma_T:
            sub = _make_hard_segment(K, L, base_algo, seg_seed, m, epsilon)
        else:
            sub = make_stationary_instance(K, L, seed=seg_seed)

        rewards[t_start:t_end] = sub

    return rewards


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _make_hard_segment(
    K: int,
    L: int,
    base_algo: str,
    seed: int,
    m: Optional[int],
    epsilon: float,
) -> np.ndarray:
    """Return a single hard sub-instance of length L for the given algorithm."""
    if base_algo == "etc":
        m_seg = m if m is not None else max(1, L // (2 * K))
        return make_etc_hard_instance(K, L, m_seg)

    if base_algo == "egreedy":
        # Use instance2 when L is even (richer hard case), else instance1
        if L % 2 == 0 and K >= 2:
            return make_egreedy_instance2(K, L)
        return make_egreedy_instance1(K, L)

    if base_algo in ("ucb_known", "ucb_unknown"):
        # Calibrate c so the break happens mid-segment and the gap is meaningful
        alpha = np.sqrt(2.0 * np.log(max(L, 2)))
        c_seg = max(1, L // (2 * K))
        Delta_seg = min(float(alpha / np.sqrt(c_seg)), 0.9)
        return make_ucb_hard_instance(K, L, c_seg, Delta_seg)

    # Fallback: stationary instance
    return make_stationary_instance(K, L, seed=seed)
