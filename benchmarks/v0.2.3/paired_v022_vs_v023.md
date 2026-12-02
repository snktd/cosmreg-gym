# CosmReg-Gym Paired Checkpoint Comparison (n = 30 episodes)

## Model Summary (with Wilson 95% CIs)

| Role | Model | Pass Count | Accuracy | Wilson 95% CI | Mean Reward | Git Commit |
|---|---|---:|---:|---|---:|---|
| Base | `claude-haiku-5-5 (v0.2.2 wrapped)` | 10/30 | **33.3%** | `[19.2%, 51.2%]` | +0.026 | `—` |
| Candidate | `claude-haiku-5-5 (v0.2.3 flat)` | 18/30 | **60.0%** | `[42.3%, 75.4%]` | +0.707 | `d4bf838` |

## Paired Significance & Flip Breakdown

- **Accuracy Delta:** **+26.67 pp** (paired bootstrap 95% CI: `[+6.67 pp, +46.67 pp]`, 10,000 resamples)
- **Exact Two-Sided McNemar p-value:** **`0.038574`**
- **Mean Reward Delta:** **+0.6803** (paired bootstrap 95% CI: `[+0.3833, +0.9899]`)
- **Paired Flips:** `both_pass=8`, **`newly_passing=10`** (base fail → candidate pass), **`newly_failing=2`** (base pass → candidate fail), `both_fail=10`

## Per-Family Breakdown

| Family | n | Base Pass | Candidate Pass | Delta | Newly Passing | Newly Failing | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ood_bp3_spray_label` | 8 | 4/8 (50.0%) | 5/8 (62.5%) | +12.5 pp | 1 | 0 | 1.0000 |
| `ood_kojic_acid_transition` | 7 | 4/7 (57.1%) | 7/7 (100.0%) | +42.9 pp | 3 | 0 | 0.2500 |
| `ood_m020_sunscreen_combo` | 7 | 1/7 (14.3%) | 2/7 (28.6%) | +14.3 pp | 2 | 1 | 1.0000 |
| `ood_paraben_acid_eq` | 8 | 1/8 (12.5%) | 4/8 (50.0%) | +37.5 pp | 4 | 1 | 0.3750 |
