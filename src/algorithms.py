import numpy as np
from typing import Optional


class ETCPolicy:
    """Explore-Then-Commit policy.

    Explores each arm exactly m times (cycling 0,1,...,K-1 repeated m times),
    then commits forever to the arm with highest empirical mean.
    Ties broken uniformly at random.
    """

    def __init__(self, K: int, m: int, seed: int = 0) -> None:
        self.K = K
        self.m = m
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self.n_k: np.ndarray = np.zeros(self.K, dtype=int)
        self.sum_k: np.ndarray = np.zeros(self.K, dtype=float)
        self._t: int = 0          # internal step counter (incremented in update)
        self._committed_arm: Optional[int] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def mean_k(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.n_k > 0, self.sum_k / self.n_k, 0.0)

    @property
    def phase(self) -> str:  # 'exploration' or 'commitment'
        return "exploration" if self._t < self.m * self.K else "commitment"

    @property
    def committed_arm(self) -> Optional[int]:
        return self._committed_arm

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def select_action(self) -> int:
        if self._t < self.m * self.K:
            # Round-robin exploration: cycle through arms 0,1,...,K-1 for m rounds
            return self._t % self.K
        # Commitment: select best arm (lazy, set once)
        if self._committed_arm is None:
            means = self.mean_k
            best = np.flatnonzero(means == means.max())
            self._committed_arm = int(self.rng.choice(best))
        return self._committed_arm

    def update(self, action: int, reward: float) -> None:
        self.n_k[action] += 1
        self.sum_k[action] += reward
        self._t += 1


# ---------------------------------------------------------------------------


class EpsilonGreedyPolicy:
    """Epsilon-greedy policy.

    With prob epsilon: uniform random arm.
    With prob 1-epsilon: arm with max empirical mean (ties broken uniformly).
    Unpulled arms start with empirical mean 0.

    Args:
        warm_start: if True, initialise each arm with a pseudo-count of 1
                    (sum=0) so the policy avoids the pure cold-start phase.
    """

    def __init__(
        self,
        K: int,
        epsilon: float,
        seed: int = 0,
        warm_start: bool = False,
    ) -> None:
        self.K = K
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.warm_start = warm_start
        self.reset()

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        if self.warm_start:
            # Pseudo-count of 1 per arm, reward sum 0 → mean 0 with n=1
            self.n_k: np.ndarray = np.ones(self.K, dtype=int)
        else:
            self.n_k = np.zeros(self.K, dtype=int)
        self.sum_k: np.ndarray = np.zeros(self.K, dtype=float)
        self._is_exploring: bool = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def mean_k(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.n_k > 0, self.sum_k / self.n_k, 0.0)

    @property
    def is_exploring(self) -> bool:
        return self._is_exploring

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def select_action(self) -> int:
        if self.rng.random() < self.epsilon:
            self._is_exploring = True
            return int(self.rng.integers(0, self.K))
        self._is_exploring = False
        means = self.mean_k
        best = np.flatnonzero(means == means.max())
        return int(self.rng.choice(best))

    def update(self, action: int, reward: float) -> None:
        self.n_k[action] += 1
        self.sum_k[action] += reward


# ---------------------------------------------------------------------------


class UCBKnownPolicy:
    """UCB with known horizon T. Index: xhat_k + sqrt(2*ln(T)/n_k).

    Unpulled arms get infinite index (sampled first).
    Ties broken uniformly at random.
    """

    def __init__(self, K: int, T: int, seed: int = 0) -> None:
        self.K = K
        self.T = T
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self.n_k: np.ndarray = np.zeros(self.K, dtype=int)
        self.sum_k: np.ndarray = np.zeros(self.K, dtype=float)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def mean_k(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.n_k > 0, self.sum_k / self.n_k, 0.0)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def select_action(self) -> int:
        # Any arm not yet pulled has infinite index → sample it first
        unpulled = np.flatnonzero(self.n_k == 0)
        if unpulled.size > 0:
            return int(self.rng.choice(unpulled))
        bonus = np.sqrt(2.0 * np.log(self.T) / self.n_k)
        indices = self.mean_k + bonus
        best = np.flatnonzero(indices == indices.max())
        return int(self.rng.choice(best))

    def update(self, action: int, reward: float) -> None:
        self.n_k[action] += 1
        self.sum_k[action] += reward


# ---------------------------------------------------------------------------


class UCBUnknownPolicy:
    """UCB with unknown horizon. Index: xhat_k + sqrt(2*ln(t)/n_k).

    Uses current round t in confidence bonus.
    Unpulled arms get infinite index (sampled first).
    Ties broken uniformly at random.
    """

    def __init__(self, K: int, seed: int = 0) -> None:
        self.K = K
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self.n_k: np.ndarray = np.zeros(self.K, dtype=int)
        self.sum_k: np.ndarray = np.zeros(self.K, dtype=float)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def mean_k(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.n_k > 0, self.sum_k / self.n_k, 0.0)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def select_action(self, t: int) -> int:
        """Select arm using UCB index at current 1-based round t."""
        unpulled = np.flatnonzero(self.n_k == 0)
        if unpulled.size > 0:
            return int(self.rng.choice(unpulled))
        bonus = np.sqrt(2.0 * np.log(t) / self.n_k)
        indices = self.mean_k + bonus
        best = np.flatnonzero(indices == indices.max())
        return int(self.rng.choice(best))

    def update(self, action: int, reward: float) -> None:
        self.n_k[action] += 1
        self.sum_k[action] += reward
