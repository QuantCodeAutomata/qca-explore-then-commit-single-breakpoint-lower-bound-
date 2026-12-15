# Bandit Algorithm Single-Breakpoint Lower-Bound Replication

This repository replicates the theoretical lower-bound constructions for multi-armed bandit algorithms in a single-breakpoint non-stationary environment. Five experiments demonstrate that ETC, Epsilon-Greedy, UCB (known and unknown horizon), and Periodic-Restart variants all suffer linear worst-case regret after a single breakpoint, matching the bounds established in the paper.

---

## Experiments

### Experiment 1 – ETC Single-Breakpoint Lower Bound (`exp/exp1_etc.py`)
Constructs the hard instance for Explore-Then-Commit. Pre-breakpoint, only arm K−1 pays a reward of 1; post-breakpoint, only arm 0 pays 1. ETC's exploration phase locks it onto arm K−1, after which every post-break round incurs regret 1.

**Theorem verified:** Total regret R = T − m exactly, and R ≥ (1 − 1/K)·T whenever m ≤ ⌊T/K⌋.

### Experiment 2 – Epsilon-Greedy Lower Bound (`exp/exp2_egreedy.py`)
Two instances show that, for any fixed ε ∈ (0, 1), the expected regret is at least T/8.

- **Instance 1:** Phase 1 (rounds 0…K−1) arm 0 pays 1; Phase 2 (rounds K…T−1) arm 1 pays 1. Epsilon-greedy is slow to discover the switch, and tau (time to first correct exploration) is geometrically distributed.
- **Instance 2 (even T):** Phase 1 (rounds 0…T/2−1) arm 0 pays 0.5; Phase 2 (rounds T/2…T−1) arm 1 pays 1. The algorithm over-exploits arm 0 based on its pre-break lead.

**Theorem verified:** For both instances the empirical worst-case mean regret ≥ T/8.

### Experiment 3 – UCB Known-Horizon Lower Bound (`exp/exp3_ucb_known.py`)
Constructs a K-arm instance with a breakpoint at round K·c. Before the break all rewards are 0 (UCB equalises pull counts); after the break arm 0 pays 1 and all others pay Δ. With probability ≈ 1 − 1/K the tiebreak selects the wrong arm and the algorithm is locked in for the remainder.

**Theorem verified:** P(wrong tiebreak) ≈ 1 − 1/K; condition (7) from the theorem ensures post-break lock-in; empirical regret matches the theoretical lower bound.

### Experiment 4 – UCB Unknown-Horizon Lower Bound (`exp/exp4_ucb_unknown.py`)
Repeats Experiment 3 with a UCB variant that does not have access to T (it uses the time-varying bonus √(2 ln t / n_k) instead of √(2 ln T / n_k)). The same belief-inertia lock-in mechanism applies.

**Theorem verified:** Unknown-horizon UCB incurs the same qualitative lower-bound regret as known-horizon UCB; neither form escapes the linear worst case.

### Experiment 5 – Periodic-Restart Lower Bounds (`exp/exp5_restarts.py`)
Two stages:

- **Stage A – Stationary restart cost:** A periodic-restart wrapper applied to a stationary K-arm Bernoulli instance. Each restart episode resets knowledge, costing at least √(K·d·T) regret, where d is the episode length.
- **Stage B – Composition:** UCB or Epsilon-Greedy with periodic restarts on the hard single-breakpoint instance. Restarts increase stationary cost without eliminating linear post-break lock-in.

**Theorem verified:** Restarts strictly increase regret on stationary instances; they do not rescue any algorithm from linear worst-case regret on the single-breakpoint problem.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/                   # Raw / auxiliary data (tracked)
├── results/
│   ├── RESULTS.md          # Summary tables filled after runs
│   └── *.csv               # Per-experiment result files (tracked)
├── src/
│   ├── __init__.py
│   ├── environment.py      # Hard-instance constructors
│   ├── algorithms.py       # ETC, Epsilon-Greedy, UCB policies
│   └── simulator.py        # run_simulation() and regret accounting
├── exp/
│   ├── exp1_etc.py
│   ├── exp2_egreedy.py
│   ├── exp3_ucb_known.py
│   ├── exp4_ucb_unknown.py
│   └── exp5_restarts.py
└── tests/
    ├── __init__.py
    ├── test_environments.py
    ├── test_algorithms.py
    └── test_experiments.py
```

---

## Installation

Requires Python ≥ 3.10.

```bash
pip install -r requirements.txt
```

---

## Running Experiments

Each script is self-contained and writes its results to `results/`.

```bash
python exp/exp1_etc.py
python exp/exp2_egreedy.py
python exp/exp3_ucb_known.py
python exp/exp4_ucb_unknown.py
python exp/exp5_restarts.py
```

Run all experiments sequentially:

```bash
for f in exp/exp*.py; do python "$f"; done
```

---

## Running Tests

```bash
pytest tests/
```

Run with verbose output and short tracebacks:

```bash
pytest tests/ -v --tb=short
```

---

## Key Theorems

| # | Algorithm | Lower-bound statement |
|---|-----------|----------------------|
| 1 | ETC (m pulls each arm) | R = T − m; R ≥ (1 − 1/K)·T when m ≤ ⌊T/K⌋ |
| 2 | ε-Greedy (fixed ε) | E[R] ≥ T/8 for both hard instances |
| 3 | UCB (known T) | R ≥ (1 − 1/K)·(T − K·c) with prob. ≥ 1 − 1/K |
| 4 | UCB (unknown T) | Same qualitative bound; time-varying bonus does not help |
| 5 | Periodic restarts | Adds ≥ √(K·d·T) stationary cost; linear lock-in persists |

---

## Results

After running experiments, populated tables appear in [`results/RESULTS.md`](results/RESULTS.md).
Individual CSV files are written to `results/` for further analysis.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
