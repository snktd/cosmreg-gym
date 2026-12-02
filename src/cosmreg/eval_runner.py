"""Reproducible evaluation runner with raw-response JSON logs, concurrency, and Markdown leaderboards."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from cosmreg.env import CosmRegEnv
from cosmreg.providers import LLMProviderClient, ProviderName, ReasoningEffort
from cosmreg.rules.engine import RuleEngine
from cosmreg.scenarios import load_scenarios
from cosmreg.schemas import Scenario, VerificationResult
from cosmreg.verifier import parse_candidate_output


def _safe_mean(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def aggregate_run_metrics(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute overall, per-tier, honest sub-score averages, and failure taxonomy counts."""
    total = len(records)
    if total == 0:
        return {"total_scenarios": 0, "pass_rate": 0.0, "mean_reward": 0.0}

    verifications: list[VerificationResult] = [
        VerificationResult.model_validate(r["verification"]) for r in records
    ]
    passed = sum(1 for v in verifications if v.passed)
    mean_reward = round(mean(v.reward for v in verifications), 4)

    tiers: dict[str, dict[str, Any]] = {}
    for tier_num in (1, 2, 3):
        tier_recs = [r for r in records if r["tier"] == tier_num]
        if not tier_recs:
            continue
        t_vers = [VerificationResult.model_validate(r["verification"]) for r in tier_recs]
        tiers[f"tier_{tier_num}"] = {
            "count": len(t_vers),
            "passed": sum(1 for v in t_vers if v.passed),
            "pass_rate": round(sum(1 for v in t_vers if v.passed) / len(t_vers), 4),
            "mean_reward": round(mean(v.reward for v in t_vers), 4),
        }

    # Sub-score averages computed strictly over applicable scenarios (skipping None!)
    sub_scores_avg = {
        "safety_recall": _safe_mean([v.sub_scores.safety_recall for v in verifications]),
        "precision": _safe_mean([v.sub_scores.precision for v in verifications]),
        "math_accuracy": _safe_mean(
            [v.sub_scores.math_accuracy for v in verifications if v.sub_scores.math_accuracy is not None]
        ),
        "citation_accuracy": _safe_mean([v.sub_scores.citation_accuracy for v in verifications]),
        "claim_classification": _safe_mean(
            [
                v.sub_scores.claim_classification
                for v in verifications
                if v.sub_scores.claim_classification is not None
            ]
        ),
        "market_verdict_accuracy": _safe_mean(
            [v.sub_scores.market_verdict_accuracy for v in verifications]
        ),
    }

    failure_counts: Counter[str] = Counter()
    for v in verifications:
        for tag in v.failure_tags:
            failure_counts[tag.value] += 1

    decoy_recs = [r for r in records if r["is_compliant_decoy"]]
    decoy_pass_rate = (
        round(
            sum(1 for r in decoy_recs if r["verification"]["passed"]) / len(decoy_recs), 4
        )
        if decoy_recs
        else None
    )

    return {
        "total_scenarios": total,
        "passed_count": passed,
        "pass_rate": round(passed / total, 4),
        "mean_reward": mean_reward,
        "compliant_decoy_pass_rate": decoy_pass_rate,
        "tiers": tiers,
        "sub_scores_mean": sub_scores_avg,
        "failure_taxonomy_counts": dict(failure_counts.most_common()),
        "mean_latency_ms": round(mean(r["latency_ms"] for r in records), 2),
        "total_tokens": sum(r["usage"].get("total_tokens", 0) for r in records),
    }


def render_markdown_report(runs: list[dict[str, Any]]) -> str:
    """Render a crisp Markdown leaderboard & failure-mode breakdown across one or more runs."""
    lines = [
        "# CosmReg-Gym (Gate 1) Evaluation Leaderboard",
        "",
        "| Provider | Model | Mode | Pass Rate | Mean Reward | Tier 1 | Tier 2 | Tier 3 | Decoy Pass | Safety Recall | Precision | Math | Citation | Claims |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt_pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val * 100:.1f}%"

    def fmt_tier(tiers: dict[str, Any], key: str) -> str:
        if key not in tiers:
            return "—"
        return f"{tiers[key]['pass_rate'] * 100:.0f}%"

    for run in runs:
        m = run["metrics"]
        s = m["sub_scores_mean"]
        mode = "open-book" if run["open_book"] else "closed-book"
        effort = run.get("reasoning_effort")
        model_label = f"{run['model']} ({effort})" if effort else run["model"]
        lines.append(
            f"| `{run['provider']}` | `{model_label}` | {mode} | "
            f"**{fmt_pct(m['pass_rate'])}** ({m['passed_count']}/{m['total_scenarios']}) | "
            f"**{m['mean_reward']:+.3f}** | "
            f"{fmt_tier(m['tiers'], 'tier_1')} | {fmt_tier(m['tiers'], 'tier_2')} | {fmt_tier(m['tiers'], 'tier_3')} | "
            f"{fmt_pct(m['compliant_decoy_pass_rate'])} | "
            f"{fmt_pct(s['safety_recall'])} | {fmt_pct(s['precision'])} | "
            f"{fmt_pct(s['math_accuracy'])} | {fmt_pct(s['citation_accuracy'])} | "
            f"{fmt_pct(s['claim_classification'])} |"
        )

    lines.extend(["", "## Failure Taxonomy Breakdown", ""])
    for run in runs:
        m = run["metrics"]
        effort = run.get("reasoning_effort")
        model_label = f"{run['model']} ({effort})" if effort else run["model"]
        lines.append(f"### `{run['provider']}/{model_label}` (Mean Reward: `{m['mean_reward']:+.3f}`)")
        counts = m["failure_taxonomy_counts"]
        if not counts:
            lines.append("- Zero failures recorded (100% pass).")
        else:
            lines.append("| Failure Tag | Occurrences |")
            lines.append("|---|---:|")
            for tag, count in counts.items():
                lines.append(f"| `{tag}` | {count} |")
        lines.append("")

    return "\n".join(lines)


def _eval_single_scenario(
    *,
    scenario: Scenario,
    rule_engine: RuleEngine,
    llm: LLMProviderClient,
    open_book: bool,
) -> dict[str, Any]:
    env = CosmRegEnv(scenarios=[scenario], rule_engine=rule_engine, open_book=open_book)
    obs, _ = env.reset(scenario_id=scenario.scenario_id)
    resp = llm.generate(
        system_prompt=obs.system_prompt,
        user_prompt=obs.user_prompt,
        scenario=scenario,
    )
    parsed_obj, parse_err = parse_candidate_output(resp.raw_text)
    _, _, _, _, step_info = env.step(resp.raw_text)
    verification: VerificationResult = step_info["verification"]

    return {
        "scenario_id": scenario.scenario_id,
        "tier": scenario.tier,
        "title": scenario.title,
        "is_compliant_decoy": scenario.is_compliant_decoy,
        "raw_response": resp.raw_text,
        "parsed_output": parsed_obj.model_dump(mode="json") if parsed_obj else None,
        "parse_error": parse_err,
        "verification": verification.model_dump(mode="json"),
        "latency_ms": resp.latency_ms,
        "attempts": resp.attempts,
        "usage": resp.usage,
    }


def evaluate_model(
    *,
    provider: ProviderName,
    model: str,
    tier: int | None = None,
    open_book: bool = False,
    reasoning_effort: ReasoningEffort | None = None,
    concurrency: int = 1,
    out_dir: Path | None = None,
    client: LLMProviderClient | None = None,
    scenarios_dir: Path | None = None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    """Run full evaluation of a single provider/model and optionally write JSON + MD reports."""
    rule_engine = RuleEngine()
    scenarios = load_scenarios(scenarios_dir=scenarios_dir, tier=tier)
    llm = client or LLMProviderClient(
        provider=provider,
        model=model,
        reasoning_effort=reasoning_effort,
        rule_engine=rule_engine,
    )

    timestamp = datetime.now(UTC)
    effort_slug = f"_{reasoning_effort}" if reasoning_effort else ""
    run_id = (
        f"{provider}_{model.replace('/', '_')}{effort_slug}_{'open' if open_book else 'closed'}_"
        f"{timestamp.strftime('%Y%m%dT%H%M%SZ')}"
    )

    workers = max(1, concurrency)
    records: list[dict[str, Any]] = []
    if workers == 1 or provider == "mock":
        for scenario in scenarios:
            records.append(
                _eval_single_scenario(
                    scenario=scenario,
                    rule_engine=rule_engine,
                    llm=llm,
                    open_book=open_book,
                )
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _eval_single_scenario,
                    scenario=scenario,
                    rule_engine=rule_engine,
                    llm=llm,
                    open_book=open_book,
                )
                for scenario in scenarios
            ]
            for fut in as_completed(futures):
                records.append(fut.result())
        records.sort(key=lambda r: r["scenario_id"])

    from cosmreg.harness import get_git_metadata

    git_commit, git_dirty = get_git_metadata()
    run_payload: dict[str, Any] = {
        "run_id": run_id,
        "provider": provider,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "open_book": open_book,
        "tier_filter": tier,
        "timestamp_utc": timestamp.isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "eval_config": {
            "provider": provider,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "open_book": open_book,
            "tier_filter": tier,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        },
        "metrics": aggregate_run_metrics(records),
        "results": records,
    }

    json_path: Path | None = None
    md_path: Path | None = None
    if out_dir is not None:
        from cosmreg.security import redact_obj

        safe_payload = redact_obj(run_payload)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{run_id}.json"
        md_path = out_dir / f"{run_id}.md"
        json_path.write_text(json.dumps(safe_payload, indent=2), encoding="utf-8")
        md_path.write_text(render_markdown_report([safe_payload]), encoding="utf-8")

    return run_payload, json_path, md_path
