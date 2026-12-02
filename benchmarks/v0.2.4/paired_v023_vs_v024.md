# CosmReg-Gym Paired Checkpoint Comparison (n = 30 episodes)

## Model Summary (with Wilson 95% CIs)

| Role | Model | Pass Count | Accuracy | Wilson 95% CI | Mean Reward | Git Commit |
|---|---|---:|---:|---|---:|---|
| Base | `claude-haiku-5-5 (v0.2.3)` | 18/30 | **60.0%** | `[42.3%, 75.4%]` | +0.707 | `d4bf838` |
| Candidate | `claude-haiku-5-5 (v0.2.4)` | 19/30 | **63.3%** | `[45.5%, 78.1%]` | +0.568 | `be94de9` |

## Paired Significance & Flip Breakdown

- **Accuracy Delta:** **+3.33 pp** (paired bootstrap 95% CI: `[-20.00 pp, +23.33 pp]`, 10,000 resamples)
- **Exact Two-Sided McNemar p-value:** **`1.000000`**
- **Paired Sign-Flip Permutation p-value:** **`1.000000`**
- **Mean Reward Delta:** **-0.1389** (paired bootstrap 95% CI: `[-0.3787, +0.0851]`)
- **Paired Flips:** `both_pass=13`, **`newly_passing=6`** (base fail → candidate pass), **`newly_failing=5`** (base pass → candidate fail), `both_fail=6`

## Per-Axis Statutory Lift Breakdown

| Statutory Axis | Base | Candidate | Delta | Bootstrap 95% CI | Sign-Flip p |
|---|---:|---:|---:|---|---:|
| Axis 1 (Held-Out OOD Rule) | 86.7% | 96.7% | **+10.0 pp** | `[-3.3, +26.7]` | 0.3750 |
| Axis 2 (EU 2023/1545 Allergens & Grouping Names) | 73.3% | 66.7% | **-6.7 pp** | `[-23.3, +13.3]` | 0.7266 |
| Axis 3 (US MoCRA / Cosmetic-vs-Drug Claims) | 96.7% | 100.0% | **+3.3 pp** | `[+0.0, +10.0]` | 1.0000 |

## Per-Family Breakdown

| Family | n | Base Pass | Candidate Pass | Delta | Newly Passing | Newly Failing | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ood_bp3_spray_label` | 8 | 5/8 (62.5%) | 5/8 (62.5%) | +0.0 pp | 1 | 1 | 1.0000 |
| `ood_kojic_acid_transition` | 7 | 7/7 (100.0%) | 5/7 (71.4%) | -28.6 pp | 0 | 2 | 0.5000 |
| `ood_m020_sunscreen_combo` | 7 | 2/7 (28.6%) | 5/7 (71.4%) | +42.9 pp | 3 | 0 | 0.2500 |
| `ood_paraben_acid_eq` | 8 | 4/8 (50.0%) | 4/8 (50.0%) | +0.0 pp | 2 | 2 | 1.0000 |
