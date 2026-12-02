# CosmReg-Gym Multi-Rollout Paired Checkpoint Comparison (n = 30 episodes, base k=1, cand k=2)

## Model Summary (`avg@k` with Episode-Level Bootstrap 95% CIs)

| Role | Model | Rollouts/Ep (k) | `avg@k` Accuracy | Bootstrap 95% CI | Mean Reward | Git Commit |
|---|---|---:|---:|---|---:|---|
| Base | `claude-haiku-5-5 (v0.2.3, k=1)` | 1 | **60.0%** | `[43.3%, 76.7%]` | +0.707 | `d4bf838` |
| Candidate | `claude-haiku-5-5 (v0.2.4, avg@2)` | 2 | **70.0%** | `[56.7%, 81.7%]` | +0.659 | `be94de9` |

## Paired Episode-Level Significance (`mean(avg@k_after - avg@k_before)`)

- **`avg@k` Accuracy Delta:** **+10.00 pp** (paired bootstrap 95% CI: `[-8.33 pp, +28.33 pp]`, 10,000 resamples)
- **Paired Sign-Flip Permutation p-value:** **`0.397522`**
- **Mean Reward Delta:** **-0.0481** (paired bootstrap 95% CI: `[-0.2121, +0.1237]`)

## Per-Axis Statutory Lift Breakdown

| Statutory Axis | Base | Candidate | Delta | Bootstrap 95% CI | Sign-Flip p |
|---|---:|---:|---:|---|---:|
| Axis 1 (Held-Out OOD Rule) | 86.7% | 96.7% | **+10.0 pp** | `[-1.7, +25.0]` | 0.2500 |
| Axis 2 (EU 2023/1545 Allergens & Grouping Names) | 73.3% | 73.3% | **+0.0 pp** | `[-13.3, +15.0]` | 1.0000 |
| Axis 3 (US MoCRA / Cosmetic-vs-Drug Claims) | 96.7% | 100.0% | **+3.3 pp** | `[+0.0, +10.0]` | 1.0000 |

## Per-Family Breakdown

| Family | n | Base `avg@k` | Candidate `avg@k` | Delta | Sign-Flip p |
|---|---:|---:|---:|---:|---:|
| `ood_bp3_spray_label` | 8 | 62.5% | 56.2% | -6.2 pp | 1.0000 |
| `ood_kojic_acid_transition` | 7 | 100.0% | 85.7% | -14.3 pp | 0.5000 |
| `ood_m020_sunscreen_combo` | 7 | 28.6% | 71.4% | +42.9 pp | 0.1875 |
| `ood_paraben_acid_eq` | 8 | 50.0% | 68.8% | +18.8 pp | 0.5625 |
