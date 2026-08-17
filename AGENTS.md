# AGENTS.md — repository knowledge

## Project purpose
Multi-armed bandit lower-bound experiments. The `src/` library provides
deterministic bandit environments, four policy classes, a simulation loop,
UCB proof helpers, and metrics.

## src/ layout

| File | Contents |
|---|---|
| `environment.py` | Six reward-matrix generators: `make_etc_hard_instance`, `make_egreedy_instance1/2`, `make_ucb_hard_instance`, `make_stationary_instance`, `make_segmented_instance` |
| `algorithms.py` | `ETCPolicy`, `EpsilonGreedyPolicy`, `UCBKnownPolicy`, `UCBUnknownPolicy` |
| `simulator.py` | `run_simulation` → `pd.DataFrame`; `compute_ucb_params`, `check_ucb_condition7`, `check_ucb_unknown_condition` |
| `metrics.py` | `compute_regret_decomposition`, `verify_etc_theorem`, `mc_summary` |

## Key design conventions

### Reward matrices
All environment functions return a `(T, K)` float64 array.
Values are deterministic (Bernoulli pre-sampled for stationary instances).
`oracle_reward[t] = rewards[t].max()`.

### Algorithm state
Every policy exposes `n_k` (int array, pull counts) and `sum_k` (float array,
reward sums). `mean_k` is a property (`np.where(n_k>0, sum_k/n_k, 0.0)`) with
`np.errstate(invalid="ignore", divide="ignore")` to suppress NumPy warnings.

### Simulator loop ordering (critical)
1. `select_action()` — sets `is_exploring`/`committed_arm` side-effects  
2. Capture `phase`, `is_exploring`, `committed_arm` (pre-update state)  
3. `policy.update(action, reward)` — increments `n_k`, `sum_k`, `_t`  
4. Record `counts_k` / `means_k` from post-update state  

`UCBUnknownPolicy.select_action(t)` receives the **1-based** round index from
the simulator (`t = i + 1`).

### ETC theorem (exact, zero float error)
For `make_etc_hard_instance(K, T, m)` + `ETCPolicy(K, m)`:
- `exploration_regret == (K-1)*m`
- `commitment_regret  == T - m*K`
- `total_regret       == T - m`

### UCB parameters
`compute_ucb_params(K, T)` returns `{alpha, c_lo, c_hi, c, Delta}` where
`Delta = alpha / sqrt(c)`.  The admissible integer search first requires
`c > alpha²`; if that yields no candidates it falls back to feasibility only.

## Dependencies
numpy, pandas, matplotlib, scipy (for exp scripts).

---

## exp/ layout

| File | Contents |
|---|---|
| `exp/__init__.py` | Empty package marker |
| `exp/exp1_etc.py` | ETC hard-instance lower-bound replication (exp_1) |
| `exp/exp2_egreedy.py` | ε-greedy hard-instance lower-bound replication (exp_2) |

Both scripts use `sys.path.insert(0, …)` at the top and try to import `src`
modules; if any import fails they fall back to fully standalone implementations
(`_USE_SRC = False`). Run either directly: `python exp/exp1_etc.py`.

### exp1_etc.py — key facts
- Parameter grid: K ∈ {2,3,5,10}, T ∈ {100,200,500,1000}, m ≤ floor(T/K)
- Standalone `run_etc_experiment(K, T, m, seed=42) -> dict` at top
- Saves 6 files to `results/`: `exp1_results.csv`, `exp1_verification.txt`,
  `exp1_cumregret.png`, `exp1_decomposition.png`, `exp1_vs_m.png`,
  `exp1_verification.png`
- Verified 92/92 parameter combos pass exact theorem checks (100%)

### exp2_egreedy.py — key facts
- Parameter grid: K ∈ {2,3,5}, T ∈ {200,400,800}, ε ∈ 9 log-spaced values
- **Instance 1 breakpoint = K** (first K rounds arm-0-best, then arm-1-best)
  - τ ~ Geometric(ε/K), E[τ] = K/ε
- **Instance 2 breakpoint = T//2** (arm-0 always pays 0.5; arm-1 pays 1 post-break)
  - Crossing condition simplifies to y(t_rel) ≥ B (arm-0 mean == 0.5 exactly)
  - B ~ Binomial(T//2, ε/K)
- Case split: ε ≤ 4K/T → Instance 1 dominates; ε > 4K/T → Instance 2 dominates
- Vectorised MC (`_simulate_egreedy_batch`): ~0.4s per (K,T,ε) combo (250× faster
  than sequential loop). Uses shape (N_MC, T) arrays; no Python inner loop.
- 100% of 81 combos satisfy worst_case_regret ≥ T/8
- Saves 5 files to `results/`: `exp2_results.csv`, `exp2_tau_dist.png`,
  `exp2_regret_vs_epsilon.png`, `exp2_mean_trajectories.png`, `exp2_worst_case.png`

### exp3_ucb_known.py — key facts
- UCB with known horizon single-breakpoint lower bound
- Parameter grid: K ∈ {2,3,5,10}, T ∈ {500,1000,5000}; valid when T > 4·K·ln(T)
- `compute_ucb_params(K, T)` returns `{alpha, c_lo, c_hi, c, Delta, valid}`;
  inline version always includes `valid` key; src wrapper injects it if missing
- Pre-break phase: all arms pull equally (exactly c times each by round K·c)
- Wrong-tiebreak event: at round K·c all indices equal; P ≈ 1 − 1/K
- Condition (7): `Delta·x/(c+x) + sqrt(2·ln(T)/(c+x)) > sqrt(2·ln(T)/c)` for each post-break x
- Bound hierarchy: lower bound < explicit bound < coarse 0.07·(1−1/K)·T
- N_MC = 1000 reps per (K, T); saves 5 files to `results/` (csv + 3 pngs + txt)
- Runtime: ~60s total

### exp4_ucb_unknown.py — key facts
- Same hard instance as exp3; UCB uses index `xhat_k + sqrt(2·ln(t)/n_k)` (t=current round)
- Unknown-horizon condition replaces ln(T) with ln(K·c+x) for post-break x
- Loads exp3_results.csv for direct side-by-side comparison
- Dispatch: `_check_unknown_cond` calls src as `check_ucb_unknown_condition(c, Delta, T, K)`
- N_MC = 1000 reps; saves 4 files (csv + 3 pngs)
- Runtime: ~60s total

### exp5_restarts.py — key facts
- Periodic restart lower-bound; wraps any policy via `RestartWrapper(factory, T, d)`
- `RestartWrapper` probes at `__init__` time whether policy needs `t` arg (sets
  `_pass_t` flag); `_local_t` tracks segment-local round count; resets on `t % L == 0`
- Always uses inline policy classes (src policy imports removed to avoid interface
  incompatibility with the H vs T horizon parameter)
- **Stage A** (stationary): vectorised numpy simulation via `_run_eps_greedy_batch`;
  N_MC=500 processed in O(T) Python loop iterations. K ∈ {2,3,5}, T ∈ {600,1200,2400}, d ∈ {1,2,4,6,12}
- **Stage B** (composition): sequential; N_MC=60 reps; deterministic hard-segment
  rewards pre-computed once outside the rep loop. K=2, T=1200, d ∈ {2,4,6,12}
- 5 algorithms: ETC (local m), epsilon-greedy, UCB-known (local L), UCB-known
  (global T), UCB-unknown (local counter via RestartWrapper reset)
- Saves: exp5_stationary.csv, exp5_composition.csv, exp5_stationary_regret.png,
  exp5_composition_regret.png, exp5_decomposition.png, exp5_benchmark_gamma{g}.png
- Runtime: ~4.5 min (Stage A ~4s, Stage B ~4m)

### Pandas `.T` collision
`df.T` is pandas transpose; always use `df["T"]` when accessing a column named
`"T"`. Both exp scripts use `df["T"]` throughout.

### src import guard pattern
```python
_USE_SRC = False
try:
    from src.environment import …
    …
    _USE_SRC = True
except Exception:
    pass
```
`_get_rewards_inst1(K, T)` / `_get_rewards_inst2(K, T)` wrap this guard so the
rest of the code is src-agnostic.
