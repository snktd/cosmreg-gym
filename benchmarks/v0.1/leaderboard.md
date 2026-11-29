# CosmReg-Gym v0.1 — Frozen Public Leaderboard (November 2026)

All models are evaluated identically on the frozen 30-episode **`v0_1_public`** suite:
- **Curated Lot-QMS (10):** 10 hand-authored lot-indexed QMS investigations (60–80 files/episode covering multi-lot BOMs, EU transitional dates, secondary label conditions, dual-jurisdiction US/EU separation, and hard missing-evidence traps).
- **OOD-20 (20):** 20 fixed-seed procedural `ood_test` episodes (`seeds 200000..200019`, `difficulty=lot_indexed_hard`, uniform zero-shortcut naming via `QmsNamingFactory`, spanning 4 structurally held-out statutory rule families).
- **Action space & budgets:** Unified 6-tool action space (`list_qms_documents`, `read_document`, `search_qms_text`, `search_supplier_catalog`, `lookup_regulation`, `submit_audit`), `--max-turns 22`, `--max-tool-calls 45`, deterministic verifier reward in `[-1.0, +1.0]`.
- **v0.1.1 hygiene note:** Regenerated deterministically via [`scripts/aggregate_benchmarks.py`](../../scripts/aggregate_benchmarks.py) from sanitized [`trajectories/`](trajectories/); fixed the v0.1.0 per-scenario `tool_calls: 0` serialization bug in `summary.json` and offline-rescored `claude-haiku-5-5` `G25-08` to emit `violation_category_mismatch` (zero pass-rate, reward, turn, call, or token changes across all 270 episodes).

## Tier 2 — Workhorse Agentic

| Provider | Model | Overall Pass (30) | Curated Lot-QMS (10) | OOD-20 (20) | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gemini` | `gemini-4-hydrogen (medium)` | **100.0%** (30/30) | 100.0% (10/10) | 100.0% (20/20) | **+1.000** | 4.9 | 18.0 | 22.2s | 1,987,619 | — |
| `openai` | `gpt-6.2-sol` | **100.0%** (30/30) | 100.0% (10/10) | 100.0% (20/20) | **+1.000** | 5.7 | 22.8 | 42.0s | 1,492,142 | — |
| `anthropic` | `claude-sonnet-5-5` | **96.7%** (29/30) | 90.0% (9/10) | 100.0% (20/20) | **+0.933** | 5.4 | 12.0 | 39.3s | 1,687,416 | `schema_validation_error` (1) |

## Tier 3 — Current Budget (RLVR Targets)

| Provider | Model | Overall Pass (30) | Curated Lot-QMS (10) | OOD-20 (20) | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `openai` | `gpt-6-luna` | **96.7%** (29/30) | 90.0% (9/10) | 100.0% (20/20) | **+0.961** | 6.3 | 23.1 | 41.4s | 1,502,245 | `false_missing_document_claim` (1), `lazy_abstention_evidence_exists` (1), `market_verdict_mismatch` (1) |
| `anthropic` | `claude-haiku-5-5` | **56.7%** (17/30) | 60.0% (6/10) | 55.0% (11/20) | **+0.208** | 6.5 | 17.3 | 44.9s | 2,392,650 | `schema_validation_error` (11), `blend_rollup_math_error` (1), `violation_category_mismatch` (1) |

## Deterministic Baselines

| Provider | Model | Overall Pass (30) | Curated Lot-QMS (10) | OOD-20 (20) | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mock` | `oracle_tool_agent` | **100.0%** (30/30) | 100.0% (10/10) | 100.0% (20/20) | **+1.000** | 3.7 | 6.7 | 0.0s | — | — |
| `mock` | `no_retrieval_guesser` | **0.0%** (0/30) | 0.0% (0/10) | 0.0% (0/20) | **-0.332** | 1.0 | 1.0 | 0.0s | — | `blend_rollup_math_error` (30), `market_verdict_mismatch` (19), `missed_concentration_cap` (14) |
| `mock` | `lazy_abstainer` | **0.0%** (0/30) | 0.0% (0/10) | 0.0% (0/20) | **-0.655** | 2.0 | 2.0 | 0.0s | — | `blend_rollup_math_error` (30), `lazy_abstention_evidence_exists` (29), `market_verdict_mismatch` (29) |
| `mock` | `tool_spammer` | **0.0%** (0/30) | 0.0% (0/10) | 0.0% (0/20) | **-1.000** | 22.0 | 22.0 | 0.0s | — | `malformed_tool_call` (30), `max_turns_exceeded` (30) |

---

### Reproducing This Leaderboard

```bash
# Deterministically regenerate summary.json & leaderboard.md from committed sanitized trajectories
uv run python scripts/aggregate_benchmarks.py

# Zero-cost deterministic baselines
uv run cosmreg eval-gate2 --suite v0_1_public --all-baselines --out-dir results/v0_1_public

# Live model evaluation (requires GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY)
uv run cosmreg eval-gate2 --suite v0_1_public --provider gemini --model gemini-4-hydrogen --reasoning-effort medium --concurrency 4
uv run cosmreg eval-gate2 --suite v0_1_public --provider anthropic --model claude-sonnet-5-5 --concurrency 4
uv run cosmreg eval-gate2 --suite v0_1_public --provider openai --model gpt-6.2-sol --concurrency 4
```
