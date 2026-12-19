#!/usr/bin/env python3
"""Deterministic benchmark trajectory exporter and leaderboard aggregator for CosmReg-Gym.

Reads saved v0_1_public run JSONs (optionally sanitizing + offline-rescoring them into
`benchmarks/v0.1/trajectories/` with strict parity assertions) and deterministically
generates `benchmarks/v0.1/summary.json` and `benchmarks/v0.1/leaderboard.md`.

Usage:
    # Re-aggregate summary.json and leaderboard.md from committed sanitized trajectories:
    uv run python scripts/aggregate_benchmarks.py

    # Export sanitized + offline-rescored trajectories from raw local run logs, then aggregate:
    uv run python scripts/aggregate_benchmarks.py --export-from results/v0_1_public
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Ensure `src/` is importable when invoked directly as `python scripts/aggregate_benchmarks.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cosmreg.axis_attribution import AXIS_KEYS, AXIS_LABELS, aggregate_axis_stats
from cosmreg.generator import CosmRegScenarioGenerator
from cosmreg.harness import get_git_metadata, load_json_maybe_gzip, load_v0_1_public_scenarios
from cosmreg.metrics import compute_do_nothing_for_scenarios, compute_stage3_honest_metrics
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import FailureTag, Scenario
from cosmreg.security import redact_obj
from cosmreg.verifier import DeterministicVerifier

RELEASE_VERSION = "0.1.1"
SNAPSHOT_DATE = "November 2026"

_TIER_ORDER = (
    "Tier 2 — Workhorse Agentic",
    "Tier 3 — Current Budget (RLVR Targets)",
    "Deterministic Baselines",
)

_MODEL_TIERS: dict[tuple[str, str], str] = {
    ("gemini", "gemini-4-hydrogen"): "Tier 2 — Workhorse Agentic",
    ("openai", "gpt-6.2-sol"): "Tier 2 — Workhorse Agentic",
    ("anthropic", "claude-sonnet-5-5"): "Tier 2 — Workhorse Agentic",
    ("openai", "gpt-6-luna"): "Tier 3 — Current Budget (RLVR Targets)",
    ("anthropic", "claude-haiku-5-5"): "Tier 3 — Current Budget (RLVR Targets)",
}

_STRIP_HEADER_CONTAINER_KEYS: frozenset[str] = frozenset(
    {
        "headers",
        "request_headers",
        "response_headers",
        "http_headers",
    }
)

_LOCAL_PATH_PATTERN = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|/root|/tmp/cosmreg[A-Za-z0-9._-]*)(?:/[^\s'\"<>]*)?"
)


def _strip_headers_and_local_paths(obj: Any) -> Any:
    """Recursively strip HTTP header containers and any local filesystem paths."""
    if isinstance(obj, str):
        return _LOCAL_PATH_PATTERN.sub("[LOCAL_PATH]", obj)
    if isinstance(obj, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in obj.items():
            if isinstance(k, str) and k.strip().lower() in _STRIP_HEADER_CONTAINER_KEYS:
                continue
            cleaned[k] = _strip_headers_and_local_paths(v)
        return cleaned
    if isinstance(obj, list):
        return [_strip_headers_and_local_paths(item) for item in obj]
    return obj


def sanitize_trajectory_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Pass a full run JSON through `redact_obj()` and strip HTTP headers / local paths."""
    redacted = redact_obj(payload)
    return _strip_headers_and_local_paths(redacted)


def _extract_submitted_audit(tool_history: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the validated submitted audit payload from `tool_history`, if present."""
    for entry in reversed(tool_history):
        if entry.get("tool_name") != "submit_audit":
            continue
        res = entry.get("result")
        if isinstance(res, dict) and res.get("submitted") is True and isinstance(res.get("audit"), dict):
            return res["audit"]
    return None


def _recompute_run_metrics(run_payload: dict[str, Any]) -> dict[str, Any]:
    """Recompute top-level `metrics` deterministically from `run_payload['scenarios']`."""
    scenarios = run_payload["scenarios"]
    n = len(scenarios)
    if n == 0:
        raise ValueError("Run payload contains 0 scenarios")

    passed_count = sum(1 for s in scenarios if s["verification"]["passed"])
    rewards = [float(s["verification"]["reward"]) for s in scenarios]
    outcome_rewards = [float(s["trajectory_metrics"]["outcome_reward"]) for s in scenarios]
    turns = [int(s["trajectory_metrics"]["turns_used"]) for s in scenarios]
    calls = [int(s["trajectory_metrics"]["total_tool_calls"]) for s in scenarios]
    invalid_calls = sum(int(s["trajectory_metrics"].get("invalid_tool_calls", 0)) for s in scenarios)
    latencies = [float(s.get("latency_ms", 0.0)) for s in scenarios]
    total_tokens = sum(int((s.get("usage") or {}).get("total_tokens", 0)) for s in scenarios)

    tag_counts: Counter[str] = Counter()
    group_buckets: dict[str, list[dict[str, Any]]] = {}
    split_buckets: dict[str, list[dict[str, Any]]] = {"curated_lot_qms": [], "ood_20": []}

    for s in scenarios:
        for tag in s["verification"].get("failure_tags", []):
            tag_counts[str(tag)] += 1
        grp = str(s.get("group", "unknown"))
        group_buckets.setdefault(grp, []).append(s)
        split = "curated_lot_qms" if str(s["scenario_id"]).startswith("G25-") else "ood_20"
        split_buckets[split].append(s)

    def _bucket_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        c = len(items)
        p = sum(1 for x in items if x["verification"]["passed"])
        mr = sum(float(x["verification"]["reward"]) for x in items) / c if c else 0.0
        return {
            "count": c,
            "passed": p,
            "pass_rate": round(p / c, 4) if c else 0.0,
            "mean_reward": round(mr, 4),
        }

    # Sort failure taxonomy deterministically by (-count, tag)
    failure_taxonomy = {
        tag: count for tag, count in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    }

    return {
        "total_scenarios": n,
        "passed_count": passed_count,
        "pass_rate": round(passed_count / n, 4),
        "mean_reward": round(sum(rewards) / n, 4),
        "mean_outcome_reward": round(sum(outcome_rewards) / n, 4),
        "mean_turns": round(sum(turns) / n, 2),
        "mean_tool_calls": round(sum(calls) / n, 2),
        "total_invalid_tool_calls": invalid_calls,
        "mean_latency_ms": round(sum(latencies) / n, 2),
        "total_tokens": total_tokens,
        "group_breakdown": {grp: _bucket_stats(group_buckets[grp]) for grp in sorted(group_buckets)},
        "failure_taxonomy": failure_taxonomy,
        "split_breakdown": {
            "curated_lot_qms": _bucket_stats(split_buckets["curated_lot_qms"]),
            "ood_20": _bucket_stats(split_buckets["ood_20"]),
        },
    }


def _discover_export_source_files(export_from: Path) -> list[Path]:
    """Collect canonical run JSON files (`v0_1_public_*.json` or `gate3_*.json`) from a local results directory."""
    candidates: list[Path] = []
    for pattern in ("v0_1_public_*.json", "gate3_*.json"):
        for search_dir in (export_from, export_from / "live"):
            if not search_dir.is_dir():
                continue
            for p in sorted(search_dir.glob(pattern)):
                if p.name.endswith("_leaderboard.json") or p.name == "summary.json":
                    continue
                candidates.append(p)
        if candidates:
            break
    if not candidates:
        raise FileNotFoundError(
            f"No v0_1_public_*.json or gate3_*.json run files found under {export_from}"
        )
    return sorted(candidates, key=lambda p: p.name)


def export_sanitized_trajectories(
    export_from: Path,
    trajectories_dir: Path,
    *,
    strict_v011_parity: bool = True,
) -> list[dict[str, Any]]:
    """Sanitize, (when v0_1_public) offline-rescore + parity-check, and export trajectories."""
    source_files = _discover_export_source_files(export_from)
    is_v01_export = all(p.name.startswith("v0_1_public_") for p in source_files)
    scenarios_by_id: dict[str, Scenario] = (
        {s.scenario_id: s for s in load_v0_1_public_scenarios()} if is_v01_export else {}
    )
    verifier = DeterministicVerifier(RuleEngine()) if is_v01_export else None

    trajectories_dir.mkdir(parents=True, exist_ok=True)
    tag_diffs: list[dict[str, Any]] = []
    total_episodes = 0

    for src_path in source_files:
        raw = json.loads(src_path.read_text(encoding="utf-8"))
        sanitized = sanitize_trajectory_payload(copy.deepcopy(raw))
        provider = str(sanitized["provider"])
        model = str(sanitized["model"])

        for row in sanitized["scenarios"]:
            total_episodes += 1
            sid = str(row["scenario_id"])
            old_v = row["verification"]
            tm = row["trajectory_metrics"]
            old_passed = bool(old_v["passed"])
            old_reward = float(old_v["reward"])
            old_tags = list(old_v.get("failure_tags", []))
            old_turns = int(tm["turns_used"])
            old_calls = int(tm["total_tool_calls"])
            old_tokens = int((row.get("usage") or {}).get("total_tokens", 0))
            old_latency = float(row.get("latency_ms", 0.0))

            submitted_audit = _extract_submitted_audit(row.get("tool_history", []))
            if is_v01_export and verifier is not None and submitted_audit is not None:
                gt_scenario = scenarios_by_id[sid]
                outcome = verifier.verify(gt_scenario, submitted_audit)
                traj_penalty = float(tm.get("trajectory_penalty", 0.0))
                rescored_reward = round(max(-1.0, min(1.0, outcome.reward - traj_penalty)), 4)
                rescored_tags = [t.value for t in outcome.failure_tags]
                if int(tm.get("invalid_tool_calls", 0)) > 0 and FailureTag.MALFORMED_TOOL_CALL.value not in rescored_tags:
                    rescored_tags.append(FailureTag.MALFORMED_TOOL_CALL.value)

                # Strict parity check: outcome, reward, turns, calls, tokens, latency MUST match v0.1.0
                if outcome.passed != old_passed:
                    raise AssertionError(
                        f"Parity failure on {provider}/{model} {sid}: passed {old_passed} -> {outcome.passed}"
                    )
                if abs(rescored_reward - old_reward) > 1e-6:
                    raise AssertionError(
                        f"Parity failure on {provider}/{model} {sid}: reward {old_reward} -> {rescored_reward}"
                    )
                if int(tm["turns_used"]) != old_turns or int(tm["total_tool_calls"]) != old_calls:
                    raise AssertionError(f"Trajectory metrics mutated on {provider}/{model} {sid}")
                if int((row.get("usage") or {}).get("total_tokens", 0)) != old_tokens:
                    raise AssertionError(f"Token usage mutated on {provider}/{model} {sid}")
                if abs(float(row.get("latency_ms", 0.0)) - old_latency) > 1e-6:
                    raise AssertionError(f"Latency mutated on {provider}/{model} {sid}")

                if rescored_tags != old_tags:
                    tag_diffs.append(
                        {
                            "provider": provider,
                            "model": model,
                            "scenario_id": sid,
                            "old_tags": old_tags,
                            "new_tags": rescored_tags,
                        }
                    )

                old_v["failure_tags"] = rescored_tags
                old_v["diagnostics"] = list(outcome.diagnostics)
                old_v["matched_violations"] = list(outcome.matched_violations)
                old_v["missed_violations"] = list(outcome.missed_violations)
                old_v["false_positive_violations"] = list(outcome.false_positive_violations)
                old_v["sub_scores"] = outcome.sub_scores.model_dump(mode="json")

            # Permanent Stage 1 diagnostic invariant on every episode
            if not old_v["passed"] and len(old_v.get("failure_tags", [])) < 1:
                raise AssertionError(
                    f"Untagged failure detected after rescore on {provider}/{model} {sid}"
                )

        if is_v01_export:
            sanitized["metrics"] = _recompute_run_metrics(sanitized)

        out_path = trajectories_dir / src_path.name
        out_path.write_text(
            json.dumps(sanitized, separators=(",", ":"), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if is_v01_export and strict_v011_parity:
        expected_diffs = [
            {
                "provider": "anthropic",
                "model": "claude-haiku-5-5",
                "scenario_id": "G25-08",
                "old_tags": [],
                "new_tags": [FailureTag.VIOLATION_CATEGORY_MISMATCH.value],
            }
        ]
        if tag_diffs != expected_diffs:
            raise AssertionError(
                f"Unexpected v0.1.1 parity diff across {total_episodes} episodes!\n"
                f"Expected: {expected_diffs}\nActual:   {tag_diffs}"
            )

    return tag_diffs


def _resolve_tier(provider: str, model: str) -> str:
    if provider == "mock":
        return "Deterministic Baselines"
    return _MODEL_TIERS.get((provider, model), "Other Models")


def _display_model(model: str, reasoning_effort: str | None) -> str:
    if reasoning_effort:
        return f"{model} ({reasoning_effort})"
    return model


def _parse_iso_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts).astimezone(UTC)


def _rescore_gate3_rows_readonly(
    run: dict[str, Any],
    *,
    verifier: DeterministicVerifier,
    generator: CosmRegScenarioGenerator,
    scenario_cache: dict[int, Scenario],
) -> list[dict[str, Any]]:
    """Re-apply current diagnostic failure tags in memory on v0.2.3+ messy_compound runs.

    Leaves raw trajectory files completely untouched on disk and asserts strict parity
    on ``passed`` and ``reward`` for every rescored episode.
    """
    rows = list(run.get("scenarios") or [])
    if run.get("suite") != "gate3_ood_test_messy_compound" or "git_commit" not in run:
        return rows

    refreshed: list[dict[str, Any]] = []
    for row in rows:
        sid = str(row.get("scenario_id", ""))
        submitted_audit = _extract_submitted_audit(row.get("tool_history") or [])
        if not sid.startswith("G3-OD-") or submitted_audit is None:
            refreshed.append(row)
            continue

        seed = int(sid.rsplit("-", 1)[-1])
        scenario = scenario_cache.get(seed)
        if scenario is None:
            scenario = generator.generate(seed, difficulty="messy_compound", split="ood_test")
            scenario_cache[seed] = scenario

        old_v = row["verification"]
        tm = row["trajectory_metrics"]
        outcome = verifier.verify(scenario, submitted_audit)
        traj_penalty = float(tm.get("trajectory_penalty", 0.0))
        rescored_reward = round(max(-1.0, min(1.0, outcome.reward - traj_penalty)), 4)

        if outcome.passed != bool(old_v["passed"]):
            raise AssertionError(
                f"Read-only rescore parity failure on {run.get('provider')}/{run.get('model')} {sid}: "
                f"passed {old_v['passed']} -> {outcome.passed}"
            )
        if abs(rescored_reward - float(old_v["reward"])) > 1e-4:
            raise AssertionError(
                f"Read-only rescore parity failure on {run.get('provider')}/{run.get('model')} {sid}: "
                f"reward {old_v['reward']} -> {rescored_reward}"
            )

        rescored_tags = [t.value for t in outcome.failure_tags]
        if (
            int(tm.get("invalid_tool_calls", 0)) > 0
            and FailureTag.MALFORMED_TOOL_CALL.value not in rescored_tags
        ):
            rescored_tags.append(FailureTag.MALFORMED_TOOL_CALL.value)

        row_copy = dict(row)
        ver_copy = dict(old_v)
        ver_copy["failure_tags"] = rescored_tags
        ver_copy["diagnostics"] = list(outcome.diagnostics)
        row_copy["verification"] = ver_copy
        refreshed.append(row_copy)

    return refreshed


def build_summary(
    trajectories_dir: Path,
    *,
    format_version: str = "auto",
    include_stage3_metrics: bool = False,
) -> dict[str, Any]:
    """Deterministically build `summary.json` directly from trajectory JSON files."""
    traj_files = sorted(
        [*trajectories_dir.glob("*.json"), *trajectories_dir.glob("*.json.gz")],
        key=lambda p: p.name,
    )
    if not traj_files:
        raise FileNotFoundError(f"No trajectory JSON files found in {trajectories_dir}")

    loaded_runs: list[tuple[Path, dict[str, Any]]] = [
        (path, load_json_maybe_gzip(path)) for path in traj_files
    ]
    if format_version == "auto":
        use_v02 = any(
            ("regulation_mode" in run or "max_schema_retries" in run)
            for _, run in loaded_runs
        )
    elif format_version == "v0.2":
        use_v02 = True
    elif format_version == "v0.1":
        use_v02 = False
    else:
        raise ValueError(f"Unsupported format_version: {format_version!r}")

    needs_gate3_rescore = any(
        run.get("suite") == "gate3_ood_test_messy_compound" and "git_commit" in run
        for _, run in loaded_runs
    )
    rescore_engine = RuleEngine() if (needs_gate3_rescore or include_stage3_metrics) else None
    rescore_verifier = DeterministicVerifier(rescore_engine) if needs_gate3_rescore and rescore_engine else None
    rescore_generator = (
        CosmRegScenarioGenerator(rule_engine=rescore_engine)
        if needs_gate3_rescore and rescore_engine
        else None
    )
    scenario_cache: dict[int, Scenario] = {}
    do_nothing_cache: dict[tuple[str, str, int, tuple[str, ...]], dict[str, dict[str, Any]]] = {}

    schema_tag = FailureTag.SCHEMA_VALIDATION_ERROR.value
    models_entries: list[dict[str, Any]] = []
    timestamps: list[datetime] = []
    suites_seen: set[str] = set()

    for path, run in loaded_runs:
        provider = str(run["provider"])
        model = str(run["model"])
        reasoning_effort = run.get("reasoning_effort")
        ts_raw = str(run["timestamp_utc"])
        timestamps.append(_parse_iso_utc(ts_raw))
        suites_seen.add(str(run.get("suite", "v0_1_public")))

        scenarios_out: list[dict[str, Any]] = []
        tag_counts: Counter[str] = Counter()
        curated_rows: list[dict[str, Any]] = []
        ood_rows: list[dict[str, Any]] = []

        total_tokens = 0
        total_invalid_calls = 0
        total_text_only_turns = 0
        total_output_truncated_turns = 0
        has_v021_turn_fields = False
        total_schema_retries = 0
        valid_json_count = 0
        compliance_failure_count = 0

        run_scenarios = (
            _rescore_gate3_rows_readonly(
                run,
                verifier=rescore_verifier,
                generator=rescore_generator,
                scenario_cache=scenario_cache,
            )
            if (rescore_verifier is not None and rescore_generator is not None)
            else run["scenarios"]
        )

        for s in run_scenarios:
            sid = str(s["scenario_id"])
            split = "curated_lot_qms" if sid.startswith("G25-") else "ood_20"
            v = s["verification"]
            tm = s["trajectory_metrics"]
            sub = v["sub_scores"]
            tool_history = s.get("tool_history", [])

            passed = bool(v["passed"])
            failure_tags = list(v.get("failure_tags", []))
            if not passed and len(failure_tags) < 1:
                raise AssertionError(
                    f"Diagnostic invariant violated: {provider}/{model} {sid} failed with empty failure_tags"
                )

            tool_calls = int(tm["total_tool_calls"])
            if len(tool_history) > 0 and tool_calls <= 0:
                raise AssertionError(
                    f"Inconsistent tool_calls={tool_calls} on non-empty tool_history ({provider}/{model} {sid})"
                )

            schema_retries = int(tm.get("schema_retries", 0))
            is_valid_json = bool(tm.get("submitted", True)) and schema_tag not in failure_tags
            if is_valid_json:
                valid_json_count += 1
                if not passed:
                    compliance_failure_count += 1

            for tag in failure_tags:
                tag_counts[str(tag)] += 1

            total_tokens += int((s.get("usage") or {}).get("total_tokens", 0))
            total_invalid_calls += int(tm.get("invalid_tool_calls", 0))
            if "text_only_turns" in tm or "output_truncated_turns" in tm:
                has_v021_turn_fields = True
            total_text_only_turns += int(tm.get("text_only_turns", 0))
            total_output_truncated_turns += int(tm.get("output_truncated_turns", 0))
            total_schema_retries += schema_retries

            math_acc = (
                round(float(sub["math_accuracy"]), 4)
                if sub.get("math_accuracy") is not None
                else None
            )
            row: dict[str, Any] = {
                "scenario_id": sid,
                "split": split,
                "passed": passed,
                "reward": round(float(v["reward"]), 4),
                "safety_recall": round(float(sub["safety_recall"]), 4),
                "precision": round(float(sub["precision"]), 4),
                "math_accuracy": math_acc,
                "citation_accuracy": round(float(sub["citation_accuracy"]), 4),
                "turns_used": int(tm["turns_used"]),
                "tool_calls": tool_calls,
                "latency_ms": round(float(s.get("latency_ms", 0.0)), 1),
                "failure_tags": failure_tags,
            }
            if use_v02:
                row["valid_json"] = is_valid_json
                row["schema_retries"] = schema_retries
            scenarios_out.append(row)
            if split == "curated_lot_qms":
                curated_rows.append(row)
            else:
                ood_rows.append(row)

        n = len(scenarios_out)
        passed_count = sum(1 for r in scenarios_out if r["passed"])
        curated_passed = sum(1 for r in curated_rows if r["passed"])
        ood_passed = sum(1 for r in ood_rows if r["passed"])

        mean_reward = round(sum(r["reward"] for r in scenarios_out) / n, 4)
        mean_turns = round(sum(r["turns_used"] for r in scenarios_out) / n, 2)
        mean_tool_calls_exact = sum(r["tool_calls"] for r in scenarios_out) / n
        mean_tool_calls = round(mean_tool_calls_exact, 2)
        mean_latency_s = round((sum(r["latency_ms"] for r in scenarios_out) / n) / 1000.0, 2)

        # Verify exact numeric consistency between per-row tool_calls and aggregate mean_tool_calls
        if abs(mean_tool_calls_exact - mean_tool_calls) > 0.0051:
            raise AssertionError("Rounding mismatch on mean_tool_calls")

        top_failure_tags = [
            {"tag": tag, "count": count}
            for tag, count in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
        ]

        metrics_dict: dict[str, Any] = {
            "total_scenarios": n,
            "passed_count": passed_count,
            "pass_rate": round(passed_count / n, 4),
        }
        if use_v02:
            metrics_dict.update(
                {
                    "valid_json_count": valid_json_count,
                    "valid_json_rate": round(valid_json_count / n, 4),
                    "format_failure_count": n - valid_json_count,
                    "format_failure_rate": round((n - valid_json_count) / n, 4),
                    "audit_pass_rate_given_valid_json": (
                        round(passed_count / valid_json_count, 4) if valid_json_count > 0 else None
                    ),
                    "total_schema_retries": total_schema_retries,
                    "mean_schema_retries": round(total_schema_retries / n, 2),
                    "compliance_failure_count": compliance_failure_count,
                    "compliance_failure_rate": round(compliance_failure_count / n, 4),
                }
            )
        metrics_dict.update(
            {
                "curated_lot_qms_passed": curated_passed,
                "curated_lot_qms_count": len(curated_rows),
                "curated_lot_qms_pass_rate": round(curated_passed / len(curated_rows), 4)
                if curated_rows
                else 0.0,
                "curated_lot_qms_mean_reward": round(
                    sum(r["reward"] for r in curated_rows) / len(curated_rows), 4
                )
                if curated_rows
                else 0.0,
                "ood_20_passed": ood_passed,
                "ood_20_count": len(ood_rows),
                "ood_20_pass_rate": round(ood_passed / len(ood_rows), 4) if ood_rows else 0.0,
                "ood_20_mean_reward": round(
                    sum(r["reward"] for r in ood_rows) / len(ood_rows), 4
                )
                if ood_rows
                else 0.0,
                "mean_reward": mean_reward,
                "mean_turns": mean_turns,
                "mean_tool_calls": mean_tool_calls,
                "total_invalid_tool_calls": total_invalid_calls,
                **(
                    {
                        "total_text_only_turns": total_text_only_turns,
                        "total_output_truncated_turns": total_output_truncated_turns,
                    }
                    if (use_v02 and has_v021_turn_fields)
                    else {}
                ),
                "mean_latency_s": mean_latency_s,
                "total_tokens": total_tokens,
                "top_failure_tags": top_failure_tags,
            }
        )
        if include_stage3_metrics:
            eval_cfg = run.get("eval_config") or {}
            diff_name = str(eval_cfg.get("difficulty") or "messy_compound")
            reg_mode = str(run.get("regulation_mode") or "raw_statute")
            max_retries = int(run.get("max_schema_retries", 1))
            unique_sids = tuple(sorted({str(r["scenario_id"]) for r in run_scenarios}))
            dn_key = (diff_name, reg_mode, max_retries, unique_sids)
            if dn_key not in do_nothing_cache:
                do_nothing_cache[dn_key] = compute_do_nothing_for_scenarios(
                    run_scenarios,
                    difficulty=diff_name,  # type: ignore[arg-type]
                    regulation_mode=reg_mode,  # type: ignore[arg-type]
                    max_schema_retries=max_retries,
                    rule_engine=rescore_engine,
                )
            s3m = compute_stage3_honest_metrics(
                run_scenarios,
                do_nothing_by_scenario_id=do_nothing_cache[dn_key] or None,
                auto_compute_do_nothing=False,
            )
            metrics_dict["submission_rate"] = s3m["submission_rate"]
            metrics_dict["schema_failure_rate"] = s3m["schema_failure_rate"]
            metrics_dict["stage3_metrics"] = s3m

        entry: dict[str, Any] = {
            "tier": _resolve_tier(provider, model),
            "provider": provider,
            "model": model,
            "display_model": _display_model(model, reasoning_effort),
            "reasoning_effort": reasoning_effort,
            "timestamp_utc": ts_raw,
            "trajectory_file": f"trajectories/{path.name}",
            "max_turns": int(run["max_turns"]),
            "max_tool_calls": int(run["max_tool_calls"]),
        }
        if use_v02:
            entry["regulation_mode"] = run.get("regulation_mode", "raw_statute")
            entry["max_schema_retries"] = int(run.get("max_schema_retries", 0))
            if "git_commit" in run:
                entry["git_commit"] = run.get("git_commit")
                entry["git_dirty"] = run.get("git_dirty")
        entry["metrics"] = metrics_dict
        entry["scenarios"] = scenarios_out
        models_entries.append(entry)

    tier_rank = {name: idx for idx, name in enumerate(_TIER_ORDER)}
    models_entries.sort(
        key=lambda m: (
            tier_rank.get(m["tier"], len(_TIER_ORDER)),
            -m["metrics"]["pass_rate"],
            -m["metrics"]["mean_reward"],
            m["metrics"]["mean_tool_calls"],
            m["display_model"],
        )
    )

    # Deterministic timestamp derived strictly from trajectory files for byte-for-byte reproducibility
    latest_ts = max(timestamps).strftime("%Y-%m-%dT%H:%M:%SZ")
    suite_name = next(iter(suites_seen)) if len(suites_seen) == 1 else "mixed"

    if use_v02:
        sample_model = models_entries[0]
        is_v024 = any(
            "git_commit" in m and m.get("git_dirty") is False for m in models_entries
        )
        is_v023 = any("git_commit" in m for m in models_entries)
        is_v022 = any(
            "total_output_truncated_turns" in m["metrics"] for m in models_entries
        )
        rel_version = (
            "0.2.4"
            if is_v024
            else ("0.2.3" if is_v023 else ("0.2.2" if is_v022 else "0.2.0"))
        )
        return {
            "benchmark": "CosmReg-Gym",
            "release_version": rel_version,
            "suite": suite_name,
            "regulation_mode": sample_model.get("regulation_mode", "raw_statute"),
            "max_schema_retries": sample_model.get("max_schema_retries", 1),
            "suite_composition": {
                "total_episodes": sample_model["metrics"]["total_scenarios"],
                "tools": [
                    "list_qms_documents",
                    "read_document",
                    "search_qms_text",
                    "search_supplier_catalog",
                    "lookup_regulation",
                    "submit_audit",
                ],
                "max_turns": sample_model["max_turns"],
                "max_tool_calls": sample_model["max_tool_calls"],
            },
            "snapshot_date": max(timestamps).strftime("%B %Y")
            if (is_v022 or is_v023 or is_v024)
            else SNAPSHOT_DATE,
            "generated_utc": latest_ts,
            "models": models_entries,
        }

    return {
        "benchmark": "CosmReg-Gym",
        "release_version": RELEASE_VERSION,
        "suite": "v0_1_public",
        "suite_composition": {
            "total_episodes": 30,
            "curated_lot_qms": "10 lot-indexed QMS audits (G25-01..G25-10, 60-80 files/episode)",
            "ood_20": "20 fixed-seed procedural ood_test episodes (seeds 200000..200019, difficulty=lot_indexed_hard, 4 held-out statutory rule families)",
            "tools": [
                "list_qms_documents",
                "read_document",
                "search_qms_text",
                "search_supplier_catalog",
                "lookup_regulation",
                "submit_audit",
            ],
            "max_turns": 22,
            "max_tool_calls": 45,
        },
        "snapshot_date": SNAPSHOT_DATE,
        "generated_utc": latest_ts,
        "models": models_entries,
    }


def _fmt_pct_count(passed: int, total: int, *, bold: bool = False) -> str:
    pct = f"{(100.0 * passed / total):.1f}%" if total else "0.0%"
    return f"**{pct}** ({passed}/{total})" if bold else f"{pct} ({passed}/{total})"


def _fmt_opt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_reward(val: float) -> str:
    return f"**{val:+.3f}**"


def _fmt_tokens(tokens: int, provider: str) -> str:
    if provider == "mock" and tokens == 0:
        return "—"
    return f"{tokens:,}"


def _fmt_tags(tags: list[dict[str, Any]]) -> str:
    if not tags:
        return "—"
    return ", ".join(f"`{t['tag']}` ({t['count']})" for t in tags[:3])


def render_leaderboard_markdown(summary: dict[str, Any]) -> str:
    """Render `leaderboard.md` deterministically from `summary` (v0.1 frozen or v0.2 split-metric)."""
    rel_ver = str(summary.get("release_version", ""))
    is_v02 = rel_ver.startswith("0.2")
    if is_v02:
        total_ep = summary["suite_composition"]["total_episodes"]
        reg_mode = summary.get("regulation_mode", "raw_statute")
        retries = summary.get("max_schema_retries", 1)
        ver_label = f"v{rel_ver}" if rel_ver in ("0.2.1", "0.2.2", "0.2.3", "0.2.4") else "v0.2.0"
        title = (
            f"# CosmReg-Gym v0.2.0 — Superseded Historical Leaderboard ({summary['snapshot_date']})"
            if rel_ver == "0.2.0"
            else f"# CosmReg-Gym {ver_label} — Benchmark Leaderboard ({summary['snapshot_date']})"
        )
        lines: list[str] = [title, ""]
        if rel_ver == "0.2.0":
            lines.extend(
                [
                    "> [!WARNING]",
                    "> **Superseded (`v0.2.0` Historical / Invalidated Answer Key):** Retained untouched for git reproducibility only. External auditing found that **25/30** frozen `v0.2.0` EU labels printed species-only botanical names without mandated Reg (EU) 2023/1545 Annex III Column (i) grouping names (under strict Column (i) grading, frozen `v0.2.0` scores drop to `gpt-6.2-sol` **7/30**, `gemini-4-hydrogen` **5/30**, and `oracle_tool_agent` **5/30**), and the `v0.2.0` generator had a raw-BOM threshold shortcut. Both defects—plus the `v0.2.1` COA assay range shortcut—are eliminated in **`v0.2.2`**.",
                    "",
                ]
            )
        elif rel_ver == "0.2.3":
            lines.extend(
                [
                    "> [!NOTE]",
                    "> **Provenance & Scope (`v0.2.3` Flattened-Schema Ablation):** Evaluated on the exact committed `v0.2.3` code immediately prior to committing (zero code edits afterward; immutable raw trajectory JSONs preserve `git_commit=d4bf838, git_dirty=True` unmodified). `gpt-6.2-sol (medium)` and `gemini-4-hydrogen (medium)` were not re-run since both already scored `100.0%` Audit Pass \\| Valid JSON on [`v0.2.2`](../v0.2.2/leaderboard.md). See [`paired_v022_vs_v023.md`](paired_v022_vs_v023.md) for the paired `claude-haiku-5-5` statistical comparison (`+26.67 pp`, exact two-sided McNemar `p = 0.0386`, Wilson 95% CIs).",
                    "",
                ]
            )
        elif rel_ver == "0.2.4":
            lines.extend(
                [
                    "> [!NOTE]",
                    "> **Clean-Tree Verification (`v0.2.4`, `git_commit=be94de9`, `git_dirty=False`):** Evaluated on clean tagged commit `v0.2.4` (`be94de9`) with explicit reporting basis (`% w/w as ester`, `% w/w RE`, `% w/w acid eq`), unmistakable `PRODUCT_LEVEL` label-warning guidance, and `FailureTag.CONCENTRATION_BASIS_MISMATCH`. `claude-haiku-5-5 (medium)` mechanically eliminated all **4 convention errors** (**0** paraben basis mismatches, **0** `PRODUCT_LEVEL` misses, **0** schema errors). Single-run overall pass-rate movement vs. `v0.2.3` (`18/30 → 19/30`, `11/30` flips, exact McNemar `p = 1.0`) sits inside per-episode sampling noise; rescored diagnostic labels break down its **11 failures** into **5** with allergen math errors (`allergen_rollup_math_error`), **6** with missed disclosures (`missed_allergen_disclosure`, overlapping on `G3-OD-200001` with math error and `G3-OD-200019` with `target_format_error`), and **1** abstention (`G3-OD-200023`). An identical-prompt Replicate #2 (`git_commit=75f2152`, `23/30 = 76.7%`) yields **`avg@2 = 70.0%`** (`42/60`, `10/30` identical-prompt flips, `0/60` convention errors). See [`axis_attribution.md`](axis_attribution.md), [`paired_v023_vs_v024.md`](paired_v023_vs_v024.md), and [`paired_v023_vs_v024_avg2.md`](paired_v023_vs_v024_avg2.md).",
                    "",
                ]
            )
        lines.extend(
            [
                f"- **Suite:** `{summary['suite']}` ({total_ep} episodes) | **Regulation Mode:** `{reg_mode}` | **Max Schema Retries:** `{retries}` (`-0.10` penalty/retry)",
                f"- **Budgets:** `--max-turns {summary['suite_composition']['max_turns']}`, `--max-tool-calls {summary['suite_composition']['max_tool_calls']}`, deterministic verifier reward in `[-1.0, +1.0]`.",
                "",
            ]
        )

        tiers_present: list[str] = []
        for m in summary["models"]:
            if m["tier"] not in tiers_present:
                tiers_present.append(m["tier"])

        has_v021_cols = any(
            "total_output_truncated_turns" in m["metrics"] for m in summary["models"]
        )
        for tier in tiers_present:
            lines.append(f"## {tier}")
            lines.append("")
            if has_v021_cols:
                lines.append(
                    "| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Invalid Tools | Text-Only Turns | Truncated Turns | Latency (s/case) | Total Tokens | Top Failure Tags |"
                )
                lines.append(
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
                )
            else:
                lines.append(
                    "| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Total Tokens | Top Failure Tags |"
                )
                lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for m in summary["models"]:
                if m["tier"] != tier:
                    continue
                met = m["metrics"]
                if has_v021_cols:
                    lines.append(
                        f"| `{m['provider']}` | `{m['display_model']}` "
                        f"| {_fmt_pct_count(met['passed_count'], met['total_scenarios'], bold=True)} "
                        f"| {_fmt_opt_pct(met.get('valid_json_rate'))} "
                        f"| {_fmt_opt_pct(met.get('audit_pass_rate_given_valid_json'))} "
                        f"| {met.get('total_schema_retries', 0)} "
                        f"| {_fmt_opt_pct(met.get('compliance_failure_rate'))} "
                        f"| {_fmt_reward(met['mean_reward'])} "
                        f"| {met['mean_turns']:.1f} "
                        f"| {met['mean_tool_calls']:.1f} "
                        f"| {met.get('total_invalid_tool_calls', 0)} "
                        f"| {met.get('total_text_only_turns', 0)} "
                        f"| {met.get('total_output_truncated_turns', 0)} "
                        f"| {met['mean_latency_s']:.1f}s "
                        f"| {_fmt_tokens(met['total_tokens'], m['provider'])} "
                        f"| {_fmt_tags(met['top_failure_tags'])} |"
                    )
                else:
                    lines.append(
                        f"| `{m['provider']}` | `{m['display_model']}` "
                        f"| {_fmt_pct_count(met['passed_count'], met['total_scenarios'], bold=True)} "
                        f"| {_fmt_opt_pct(met.get('valid_json_rate'))} "
                        f"| {_fmt_opt_pct(met.get('audit_pass_rate_given_valid_json'))} "
                        f"| {met.get('total_schema_retries', 0)} "
                        f"| {_fmt_opt_pct(met.get('compliance_failure_rate'))} "
                        f"| {_fmt_reward(met['mean_reward'])} "
                        f"| {met['mean_turns']:.1f} "
                        f"| {met['mean_tool_calls']:.1f} "
                        f"| {met['mean_latency_s']:.1f}s "
                        f"| {_fmt_tokens(met['total_tokens'], m['provider'])} "
                        f"| {_fmt_tags(met['top_failure_tags'])} |"
                    )
            lines.append("")
        if any("stage3_metrics" in m["metrics"] for m in summary["models"]):
            lines.extend(
                [
                    "## Honest Stage 3 Diagnostics",
                    "",
                    "| Provider | Model | Submission Rate | Schema Fail | Decoy Pass / Rew | Real-Viol Pass / Rew | Allergen Recall (FPs) | Below Do-Nothing | Zero-Var Groups |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for m in summary["models"]:
                s3 = m["metrics"].get("stage3_metrics")
                if not s3:
                    continue
                dec = s3["seed_type_breakdown"]["decoy"]
                real = s3["seed_type_breakdown"]["real_violation"]
                alg = s3["allergen_disclosure"]
                dn = s3.get("do_nothing_baseline")
                alg_str = (
                    f"{alg['matched']}/{alg['ground_truth']} ({alg['false_positives']} FP)"
                    if alg["ground_truth"] > 0
                    else f"0/0 ({alg['false_positives']} FP)"
                )
                dn_str = (
                    f"{dn['below_do_nothing_count']}/{s3['total_rollouts']} ({dn['below_do_nothing_rate']*100:.1f}%)"
                    if dn is not None
                    else "—"
                )
                lines.append(
                    f"| `{m['provider']}` | `{m['display_model']}` "
                    f"| {s3['submission_rate']*100:.1f}% ({s3['submitted_count']}/{s3['total_rollouts']}) "
                    f"| {s3['schema_failure_rate']*100:.1f}% ({s3['schema_failure_count']}) "
                    f"| {dec['pass_rate']*100:.1f}% ({dec['mean_reward']:+.3f}) "
                    f"| {real['pass_rate']*100:.1f}% ({real['mean_reward']:+.3f}) "
                    f"| {alg_str} | {dn_str} "
                    f"| {s3['zero_variance_group_count']}/{s3['unique_seeds']} ({s3['zero_variance_group_rate']*100:.1f}%) |"
                )
            lines.append("")
        return "\n".join(lines)

    lines = [
        f"# CosmReg-Gym v0.1 — Frozen Public Leaderboard ({summary['snapshot_date']})",
        "",
        "All models are evaluated identically on the frozen 30-episode **`v0_1_public`** suite:",
        "- **Curated Lot-QMS (10):** 10 hand-authored lot-indexed QMS investigations (60–80 files/episode covering multi-lot BOMs, EU transitional dates, secondary label conditions, dual-jurisdiction US/EU separation, and hard missing-evidence traps).",
        "- **OOD-20 (20):** 20 fixed-seed procedural `ood_test` episodes (`seeds 200000..200019`, `difficulty=lot_indexed_hard`, uniform zero-shortcut naming via `QmsNamingFactory`, spanning 4 structurally held-out statutory rule families).",
        "- **Action space & budgets:** Unified 6-tool action space (`list_qms_documents`, `read_document`, `search_qms_text`, `search_supplier_catalog`, `lookup_regulation`, `submit_audit`), `--max-turns 22`, `--max-tool-calls 45`, deterministic verifier reward in `[-1.0, +1.0]`.",
        "- **v0.1.1 hygiene note:** Regenerated deterministically via [`scripts/aggregate_benchmarks.py`](../../scripts/aggregate_benchmarks.py) from sanitized [`trajectories/`](trajectories/); fixed the v0.1.0 per-scenario `tool_calls: 0` serialization bug in `summary.json` and offline-rescored `claude-haiku-5-5` `G25-08` to emit `violation_category_mismatch` (zero pass-rate, reward, turn, call, or token changes across all 270 episodes).",
        "",
    ]

    tiers_present = []
    for m in summary["models"]:
        if m["tier"] not in tiers_present:
            tiers_present.append(m["tier"])

    for tier in tiers_present:
        lines.append(f"## {tier}")
        lines.append("")
        lines.append(
            "| Provider | Model | Overall Pass (30) | Curated Lot-QMS (10) | OOD-20 (20) | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Total Tokens | Top Failure Tags |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for m in summary["models"]:
            if m["tier"] != tier:
                continue
            met = m["metrics"]
            lines.append(
                f"| `{m['provider']}` | `{m['display_model']}` "
                f"| {_fmt_pct_count(met['passed_count'], met['total_scenarios'], bold=True)} "
                f"| {_fmt_pct_count(met['curated_lot_qms_passed'], met['curated_lot_qms_count'])} "
                f"| {_fmt_pct_count(met['ood_20_passed'], met['ood_20_count'])} "
                f"| {_fmt_reward(met['mean_reward'])} "
                f"| {met['mean_turns']:.1f} "
                f"| {met['mean_tool_calls']:.1f} "
                f"| {met['mean_latency_s']:.1f}s "
                f"| {_fmt_tokens(met['total_tokens'], m['provider'])} "
                f"| {_fmt_tags(met['top_failure_tags'])} |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "### Reproducing This Leaderboard",
            "",
            "```bash",
            "# Deterministically regenerate summary.json & leaderboard.md from committed sanitized trajectories",
            "uv run python scripts/aggregate_benchmarks.py",
            "",
            "# Zero-cost deterministic baselines",
            "uv run cosmreg eval-gate2 --suite v0_1_public --all-baselines --out-dir results/v0_1_public",
            "",
            "# Live model evaluation (requires GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY)",
            "uv run cosmreg eval-gate2 --suite v0_1_public --provider gemini --model gemini-4-hydrogen --reasoning-effort medium --concurrency 4",
            "uv run cosmreg eval-gate2 --suite v0_1_public --provider anthropic --model claude-sonnet-5-5 --concurrency 4",
            "uv run cosmreg eval-gate2 --suite v0_1_public --provider openai --model gpt-6.2-sol --concurrency 4",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


_FAMILY_TITLE_RE = re.compile(r"\(([a-z0-9_]+)\)")


def build_axis_report(trajectories_dir: Path) -> dict[str, Any]:
    """Compute statutory 3-axis accuracy & failure attribution across all models in `trajectories_dir`."""
    traj_files = sorted(trajectories_dir.glob("*.json"))
    if not traj_files:
        raise FileNotFoundError(f"No trajectory JSON files found in {trajectories_dir}")

    parsed_runs: list[dict[str, Any]] = []
    for path in traj_files:
        run = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(run, dict) or "provider" not in run or "scenarios" not in run:
            continue
        parsed_runs.append(run)

    needs_gate3_rescore = any(
        run.get("suite") == "gate3_ood_test_messy_compound" and "git_commit" in run
        for run in parsed_runs
    )
    rescore_engine = RuleEngine() if needs_gate3_rescore else None
    rescore_verifier = DeterministicVerifier(rescore_engine) if rescore_engine else None
    rescore_generator = (
        CosmRegScenarioGenerator(rule_engine=rescore_engine) if rescore_engine else None
    )
    scenario_cache: dict[int, Scenario] = {}

    models_out: list[dict[str, Any]] = []
    for run in parsed_runs:
        provider = str(run["provider"])
        model = str(run["model"])
        effort = run.get("reasoning_effort")
        scenarios = (
            _rescore_gate3_rows_readonly(
                run,
                verifier=rescore_verifier,
                generator=rescore_generator,
                scenario_cache=scenario_cache,
            )
            if (rescore_verifier is not None and rescore_generator is not None)
            else list(run.get("scenarios") or [])
        )
        axes = aggregate_axis_stats(scenarios)

        by_family: dict[str, list[dict[str, Any]]] = {}
        for row in scenarios:
            m = _FAMILY_TITLE_RE.search(str(row.get("title", "")))
            if m:
                by_family.setdefault(m.group(1), []).append(row)
        per_family_axes = {
            fam: {
                "n": len(rows),
                "overall_passed": sum(1 for r in rows if r["verification"]["passed"]),
                "overall_pass_rate": round(
                    sum(1 for r in rows if r["verification"]["passed"]) / len(rows), 4
                ),
                "axes": aggregate_axis_stats(rows),
            }
            for fam, rows in sorted(by_family.items())
        }

        models_out.append(
            {
                "tier": _resolve_tier(provider, model),
                "provider": provider,
                "model": model,
                "display_model": _display_model(model, effort),
                "total_episodes": len(scenarios),
                "overall_passed": sum(1 for r in scenarios if r["verification"]["passed"]),
                "overall_pass_rate": round(
                    sum(1 for r in scenarios if r["verification"]["passed"]) / len(scenarios), 4
                )
                if scenarios
                else 0.0,
                "axes": axes,
                "per_family_axes": per_family_axes,
            }
        )

    tier_rank = {name: idx for idx, name in enumerate(_TIER_ORDER)}
    models_out.sort(
        key=lambda m: (
            tier_rank.get(m["tier"], len(_TIER_ORDER)),
            -m["overall_pass_rate"],
            m["display_model"],
        )
    )
    try:
        traj_label = trajectories_dir.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except ValueError:
        traj_label = trajectories_dir.as_posix()
    return {
        "trajectories_dir": traj_label,
        "axes": {k: AXIS_LABELS[k] for k in AXIS_KEYS},
        "models": models_out,
    }


def render_axis_report_markdown(axis_report: dict[str, Any]) -> str:
    """Render per-axis statutory accuracy & failure attribution as Markdown."""
    lines = [
        "# CosmReg-Gym Statutory 3-Axis Attribution Report",
        "",
        "| Provider | Model | Overall Pass | Axis 1 (Held-Out OOD Rule) | Axis 2 (EU 2023/1545 Allergens) | Axis 3 (US MoCRA / Claims) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in axis_report["models"]:
        n = m["total_episodes"]
        a1 = m["axes"]["axis_1_heldout_ood"]
        a2 = m["axes"]["axis_2_eu_allergens"]
        a3 = m["axes"]["axis_3_us_mocra_claims"]
        lines.append(
            f"| `{m['provider']}` | `{m['display_model']}` "
            f"| **{m['overall_pass_rate']*100:.1f}%** ({m['overall_passed']}/{n}) "
            f"| {a1['pass_rate']*100:.1f}% ({a1['passed_count']}/{n}, fail={a1['failed_count']}) "
            f"| {a2['pass_rate']*100:.1f}% ({a2['passed_count']}/{n}, fail={a2['failed_count']}) "
            f"| {a3['pass_rate']*100:.1f}% ({a3['passed_count']}/{n}, fail={a3['failed_count']}) |"
        )

    for m in axis_report["models"]:
        if m["provider"] == "mock" or not m["per_family_axes"]:
            continue
        lines.extend(
            [
                "",
                f"## Per-Family × Statutory Axis Breakdown — `{m['provider']}/{m['display_model']}`",
                "",
                "| Product Family | n | Overall Pass | Axis 1 (Held-Out OOD) | Axis 2 (EU Allergens) | Axis 3 (US MoCRA / Claims) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for fam, fd in m["per_family_axes"].items():
            fn = fd["n"]
            a1 = fd["axes"]["axis_1_heldout_ood"]
            a2 = fd["axes"]["axis_2_eu_allergens"]
            a3 = fd["axes"]["axis_3_us_mocra_claims"]
            lines.append(
                f"| `{fam}` | {fn} | {fd['overall_passed']}/{fn} ({fd['overall_pass_rate']*100:.1f}%) "
                f"| {a1['passed_count']}/{fn} ({a1['pass_rate']*100:.1f}%) "
                f"| {a2['passed_count']}/{fn} ({a2['pass_rate']*100:.1f}%) "
                f"| {a3['passed_count']}/{fn} ({a3['pass_rate']*100:.1f}%) |"
            )

    return "\n".join(lines) + "\n"


def aggregate_to_dir(
    trajectories_dir: Path,
    out_dir: Path,
    *,
    format_version: str = "auto",
    include_stage3_metrics: bool = False,
) -> tuple[Path, Path, dict[str, Any]]:
    """Build and write `summary.json` and `leaderboard.md` from `trajectories_dir`."""
    summary = build_summary(
        trajectories_dir,
        format_version=format_version,
        include_stage3_metrics=include_stage3_metrics,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    leaderboard_path = out_dir / "leaderboard.md"

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    leaderboard_path.write_text(
        render_leaderboard_markdown(summary),
        encoding="utf-8",
    )
    return summary_path, leaderboard_path, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export secret-redacted benchmark trajectories and deterministically aggregate summary.json & leaderboard.md."
    )
    parser.add_argument(
        "--trajectories-dir",
        type=Path,
        default=_REPO_ROOT / "benchmarks" / "v0.1" / "trajectories",
        help="Directory containing sanitized trajectory JSON files (default: benchmarks/v0.1/trajectories).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "benchmarks" / "v0.1",
        help="Output directory for summary.json and leaderboard.md (default: benchmarks/v0.1).",
    )
    parser.add_argument(
        "--export-from",
        type=Path,
        default=None,
        help="Optional raw run results directory (e.g. results/v0_1_public) to sanitize, offline-rescore, and export into --trajectories-dir before aggregating.",
    )
    parser.add_argument(
        "--format-version",
        choices=["auto", "v0.1", "v0.2"],
        default="auto",
        help="Output schema/leaderboard format: 'auto' (v0.2 when regulation_mode/max_schema_retries present, else frozen v0.1), 'v0.1', or 'v0.2'.",
    )
    parser.add_argument(
        "--include-stage3-metrics",
        action="store_true",
        help="Include honest Stage 3 diagnostic metrics (submission/schema failure rates, decoy vs. real-violation splits, allergen recall, do-nothing baseline). Default off to preserve frozen v0.2.* byte-for-byte schemas.",
    )
    parser.add_argument(
        "--no-strict-v011-parity",
        action="store_true",
        help="Disable the v0.1.1 single-episode G25-08 tag-diff parity assertion when exporting custom runs.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow exporting benchmark runs from a dirty git working tree (git_dirty=True). Off by default so official exports record clean commits.",
    )
    parser.add_argument(
        "--axis-report",
        action="store_true",
        help="Print deterministic 3-axis statutory attribution report (Axis 1 Held-Out OOD / Axis 2 EU Allergens / Axis 3 US MoCRA & Claims) without mutating frozen benchmark files.",
    )
    parser.add_argument(
        "--axis-report-json",
        type=Path,
        default=None,
        help="Optional output path to save the 3-axis attribution report as JSON.",
    )
    parser.add_argument(
        "--axis-report-md",
        type=Path,
        default=None,
        help="Optional output path to save the 3-axis attribution report as Markdown.",
    )
    args = parser.parse_args(argv)

    if args.axis_report or args.axis_report_json is not None or args.axis_report_md is not None:
        axis_report = build_axis_report(args.trajectories_dir)
        axis_md = render_axis_report_markdown(axis_report)
        if args.axis_report_json is not None:
            args.axis_report_json.parent.mkdir(parents=True, exist_ok=True)
            args.axis_report_json.write_text(
                json.dumps(axis_report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        if args.axis_report_md is not None:
            args.axis_report_md.parent.mkdir(parents=True, exist_ok=True)
            args.axis_report_md.write_text(axis_md, encoding="utf-8")
        if args.axis_report:
            print(axis_md, end="")
        if args.export_from is None and (
            args.axis_report or args.axis_report_json is not None or args.axis_report_md is not None
        ):
            return 0

    if args.export_from is not None:
        if not args.allow_dirty:
            git_commit, git_dirty = get_git_metadata()
            if git_dirty is True:
                print(
                    f"ERROR: Refusing benchmark export from a dirty git working tree "
                    f"(HEAD={git_commit}, git_dirty=True). Commit changes first or pass --allow-dirty.",
                    file=sys.stderr,
                )
                return 2
            for src_path in _discover_export_source_files(args.export_from):
                src_payload = load_json_maybe_gzip(src_path)
                if src_payload.get("provider") != "mock" and src_payload.get("git_dirty") is True:
                    print(
                        f"ERROR: Refusing benchmark export of dirty live run {src_path.name} "
                        f"(git_commit={src_payload.get('git_commit')}, git_dirty=True). "
                        "Re-run on a clean commit or pass --allow-dirty explicitly.",
                        file=sys.stderr,
                    )
                    return 2

        diffs = export_sanitized_trajectories(
            args.export_from,
            args.trajectories_dir,
            strict_v011_parity=not args.no_strict_v011_parity,
        )
        print(
            f"Exported sanitized trajectories to {args.trajectories_dir} "
            f"(offline rescore parity OK; tag diffs={len(diffs)})."
        )
        for d in diffs:
            print(
                f"  - {d['provider']}/{d['model']} {d['scenario_id']}: "
                f"{d['old_tags']} -> {d['new_tags']}"
            )

    summary_path, leaderboard_path, summary = aggregate_to_dir(
        args.trajectories_dir,
        args.out_dir,
        format_version=args.format_version,
        include_stage3_metrics=args.include_stage3_metrics,
    )
    print(
        f"Wrote {summary_path} and {leaderboard_path} "
        f"({len(summary['models'])} models, release v{summary['release_version']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
