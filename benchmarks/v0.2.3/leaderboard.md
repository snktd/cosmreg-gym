# CosmReg-Gym v0.2.3 — Benchmark Leaderboard (December 2026)

> [!NOTE]
> **Provenance & Scope (`v0.2.3` Flattened-Schema Ablation):** Evaluated on the exact committed `v0.2.3` code immediately prior to committing (zero code edits afterward; immutable raw trajectory JSONs preserve `git_commit=d4bf838, git_dirty=True` unmodified). `gpt-6.2-sol (medium)` and `gemini-4-hydrogen (medium)` were not re-run since both already scored `100.0%` Audit Pass \| Valid JSON on [`v0.2.2`](../v0.2.2/leaderboard.md). See [`paired_v022_vs_v023.md`](paired_v022_vs_v023.md) for the paired `claude-haiku-5-5` statistical comparison (`+26.67 pp`, exact two-sided McNemar `p = 0.0386`, Wilson 95% CIs).

- **Suite:** `gate3_ood_test_messy_compound` (30 episodes) | **Regulation Mode:** `raw_statute` | **Max Schema Retries:** `1` (`-0.10` penalty/retry)
- **Budgets:** `--max-turns 28`, `--max-tool-calls 55`, deterministic verifier reward in `[-1.0, +1.0]`.

## Tier 3 — Current Budget (RLVR Targets)

| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Invalid Tools | Text-Only Turns | Truncated Turns | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `anthropic` | `claude-haiku-5-5 (medium)` | **60.0%** (18/30) | 100.0% | 60.0% | 0 | 40.0% | **+0.707** | 9.7 | 38.6 | 0 | 0 | 0 | 68.0s | 8,280,386 | `market_verdict_mismatch` (6), `missed_allergen_disclosure` (5), `allergen_rollup_math_error` (4) |

## Deterministic Baselines

| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Invalid Tools | Text-Only Turns | Truncated Turns | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mock` | `oracle_tool_agent` | **100.0%** (30/30) | 100.0% | 100.0% | 0 | 0.0% | **+1.000** | 4.0 | 7.0 | 0 | 0 | 0 | 0.0s | — | — |
| `mock` | `no_retrieval_guesser` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.207** | 1.0 | 1.0 | 0 | 0 | 0 | 0.0s | — | `blend_rollup_math_error` (30), `cosmetic_vs_drug_claim_miss` (21), `market_verdict_mismatch` (16) |
| `mock` | `lazy_abstainer` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.638** | 2.0 | 2.0 | 0 | 0 | 0 | 0.0s | — | `blend_rollup_math_error` (30), `lazy_abstention_evidence_exists` (30), `market_verdict_mismatch` (30) |
| `mock` | `tool_spammer` | **0.0%** (0/30) | 0.0% | — | 0 | 0.0% | **-1.000** | 28.0 | 28.0 | 840 | 0 | 0 | 0.0s | — | `malformed_tool_call` (30), `max_turns_exceeded` (30) |
