# CosmReg-Gym Statutory 3-Axis Attribution Report

| Provider | Model | Overall Pass | Axis 1 (Held-Out OOD Rule) | Axis 2 (EU 2023/1545 Allergens) | Axis 3 (US MoCRA / Claims) |
|---|---|---:|---:|---:|---:|
| `anthropic` | `claude-haiku-5-5 (medium)` | **63.3%** (19/30) | 96.7% (29/30, fail=1) | 66.7% (20/30, fail=10) | 100.0% (30/30, fail=0) |
| `mock` | `oracle_tool_agent` | **100.0%** (30/30) | 100.0% (30/30, fail=0) | 100.0% (30/30, fail=0) | 100.0% (30/30, fail=0) |
| `mock` | `lazy_abstainer` | **0.0%** (0/30) | 0.0% (0/30, fail=30) | 70.0% (21/30, fail=9) | 30.0% (9/30, fail=21) |
| `mock` | `no_retrieval_guesser` | **0.0%** (0/30) | 0.0% (0/30, fail=30) | 70.0% (21/30, fail=9) | 30.0% (9/30, fail=21) |
| `mock` | `tool_spammer` | **0.0%** (0/30) | 0.0% (0/30, fail=30) | 0.0% (0/30, fail=30) | 0.0% (0/30, fail=30) |

## Per-Family × Statutory Axis Breakdown — `anthropic/claude-haiku-5-5 (medium)`

| Product Family | n | Overall Pass | Axis 1 (Held-Out OOD) | Axis 2 (EU Allergens) | Axis 3 (US MoCRA / Claims) |
|---|---:|---:|---:|---:|---:|
| `ood_bp3_spray_label` | 8 | 5/8 (62.5%) | 8/8 (100.0%) | 5/8 (62.5%) | 8/8 (100.0%) |
| `ood_kojic_acid_transition` | 7 | 5/7 (71.4%) | 6/7 (85.7%) | 6/7 (85.7%) | 7/7 (100.0%) |
| `ood_m020_sunscreen_combo` | 7 | 5/7 (71.4%) | 7/7 (100.0%) | 5/7 (71.4%) | 7/7 (100.0%) |
| `ood_paraben_acid_eq` | 8 | 4/8 (50.0%) | 8/8 (100.0%) | 4/8 (50.0%) | 8/8 (100.0%) |
