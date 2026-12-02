# CosmReg-Gym v0.2.4 — Benchmark Leaderboard (December 2026)

> [!NOTE]
> **Clean-Tree Verification (`v0.2.4`, `git_commit=be94de9`, `git_dirty=False`):** Evaluated on clean tagged commit `v0.2.4` (`be94de9`) with explicit reporting basis (`% w/w as ester`, `% w/w RE`, `% w/w acid eq`), unmistakable `PRODUCT_LEVEL` label-warning guidance, and `FailureTag.CONCENTRATION_BASIS_MISMATCH`. `claude-haiku-5-5 (medium)` recorded **0** basis errors, **0** math errors, **0** `PRODUCT_LEVEL` misses, and **0** schema errors (**96.7%** Axis 1 Held-Out OOD Rule, **100.0%** Axis 3 US MoCRA/Claims; 10/11 misses are Axis 2 EU 2023/1545 allergens). See [`axis_attribution.md`](axis_attribution.md) and [`paired_v023_vs_v024.md`](paired_v023_vs_v024.md).

- **Suite:** `gate3_ood_test_messy_compound` (30 episodes) | **Regulation Mode:** `raw_statute` | **Max Schema Retries:** `1` (`-0.10` penalty/retry)
- **Budgets:** `--max-turns 28`, `--max-tool-calls 55`, deterministic verifier reward in `[-1.0, +1.0]`.

## Tier 3 — Current Budget (RLVR Targets)

| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Invalid Tools | Text-Only Turns | Truncated Turns | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `anthropic` | `claude-haiku-5-5 (medium)` | **63.3%** (19/30) | 100.0% | 63.3% | 0 | 36.7% | **+0.568** | 10.2 | 38.8 | 0 | 0 | 0 | 64.6s | 8,678,230 | `market_verdict_mismatch` (8), `false_positive_flag` (6), `missed_allergen_disclosure` (6) |

## Deterministic Baselines

| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Invalid Tools | Text-Only Turns | Truncated Turns | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mock` | `oracle_tool_agent` | **100.0%** (30/30) | 100.0% | 100.0% | 0 | 0.0% | **+1.000** | 4.0 | 7.0 | 0 | 0 | 0 | 0.0s | — | — |
| `mock` | `no_retrieval_guesser` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.207** | 1.0 | 1.0 | 0 | 0 | 0 | 0.0s | — | `blend_rollup_math_error` (30), `cosmetic_vs_drug_claim_miss` (21), `market_verdict_mismatch` (16) |
| `mock` | `lazy_abstainer` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.638** | 2.0 | 2.0 | 0 | 0 | 0 | 0.0s | — | `blend_rollup_math_error` (30), `lazy_abstention_evidence_exists` (30), `market_verdict_mismatch` (30) |
| `mock` | `tool_spammer` | **0.0%** (0/30) | 0.0% | — | 0 | 0.0% | **-1.000** | 28.0 | 28.0 | 840 | 0 | 0 | 0.0s | — | `malformed_tool_call` (30), `max_turns_exceeded` (30) |
