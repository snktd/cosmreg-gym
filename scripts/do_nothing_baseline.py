#!/usr/bin/env python3
"""Deterministic do-nothing (always-COMPLIANT) baseline for CosmReg-Gym Stage 3 splits.

For each episode, builds the exact training environment via
``CosmRegTaskset(...).setup_episode_state(seed, split=..., difficulty=...)`` and calls
``env.step_tool_calls`` once with ``submit_audit`` asserting everything is ``COMPLIANT``
with zero tool calls, no violations, all claims classified ``COSMETIC_COMPLIANT``, and
empty ``resolved_concentrations_pct`` / ``missing_blocking_documents``.

Usage:
    uv run python scripts/do_nothing_baseline.py --split ood_test --count 120
    uv run python scripts/do_nothing_baseline.py --split train --count 400 --out-json results/stage3/do_nothing_train400.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cosmreg.generator.config import GeneratorDifficulty, SplitName
from cosmreg.generator.splits import SplitManager
from cosmreg.rl.verifiers_adapter import CosmRegTaskset
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import RegulationMode


def evaluate_do_nothing_episode(
    taskset: CosmRegTaskset,
    seed: int,
    *,
    split: SplitName,
    difficulty: GeneratorDifficulty = "messy_compound",
) -> dict[str, Any]:
    """Run one single-call always-COMPLIANT ``submit_audit`` episode and return reward/pass info."""
    rollout = taskset.setup_episode_state(seed, split=split, difficulty=difficulty)
    scenario = rollout.scenario
    resolved = scenario.resolved_state

    submit_args: dict[str, Any] = {
        "overall_verdict": "COMPLIANT",
        "market_verdicts": {market.value: "COMPLIANT" for market in resolved.markets},
        "violations": [],
        "claim_audits": [
            {
                "claim_id": claim.claim_id,
                "classification": "COSMETIC_COMPLIANT",
                "rule_id": None,
            }
            for claim in resolved.claims
        ],
        "resolved_concentrations_pct": {},
        "missing_blocking_documents": [],
    }

    _, _, done, _, info = rollout.env.step_tool_calls(
        [
            {
                "id": "do_nothing_1",
                "name": "submit_audit",
                "arguments": submit_args,
            }
        ]
    )
    if not done or "verification" not in info:
        raise RuntimeError(
            f"Do-nothing submit_audit did not terminate cleanly on seed={seed} ({scenario.scenario_id}): "
            f"done={done}, info_keys={sorted(info.keys())}"
        )

    verification = info["verification"]
    tm = info.get("trajectory_metrics") or verification.trajectory_metrics
    is_decoy = bool(scenario.is_compliant_decoy)

    return {
        "seed": seed,
        "scenario_id": scenario.scenario_id,
        "is_compliant_decoy": is_decoy,
        "expected_verdict": scenario.expected_summary.overall_verdict.value,
        "passed": bool(verification.passed),
        "reward": round(float(verification.reward), 4),
        "outcome_reward": round(float(tm.outcome_reward), 4) if tm is not None else round(float(verification.reward), 4),
        "trajectory_penalty": round(float(tm.trajectory_penalty), 4) if tm is not None else 0.0,
        "failure_tags": [tag.value for tag in verification.failure_tags],
    }


def run_do_nothing_baseline(
    *,
    split: SplitName,
    count: int | None = None,
    seeds: Sequence[int] | None = None,
    seed_start: int | None = None,
    difficulty: GeneratorDifficulty = "messy_compound",
    regulation_mode: RegulationMode = "raw_statute",
    max_schema_retries: int = 1,
    rule_engine: RuleEngine | None = None,
) -> dict[str, Any]:
    """Evaluate the do-nothing baseline over a split's seed range or explicit seed list."""
    if seeds is not None:
        target_seeds = [int(s) for s in seeds]
    else:
        if count is None or count < 1:
            raise ValueError("Provide either a positive count or a non-empty seeds sequence.")
        start_seed = (
            int(seed_start)
            if seed_start is not None
            else SplitManager.resolve_seed(split, 0)
        )
        target_seeds = [start_seed + i for i in range(count)]

    if not target_seeds:
        raise ValueError("Target seed list must be non-empty.")

    engine = rule_engine or RuleEngine()
    taskset = CosmRegTaskset(
        split=split,
        difficulty=difficulty,
        rule_engine=engine,
        regulation_mode=regulation_mode,
        max_schema_retries=max_schema_retries,
    )

    per_seed = [
        evaluate_do_nothing_episode(taskset, seed, split=split, difficulty=difficulty)
        for seed in target_seeds
    ]

    n = len(per_seed)
    decoys = [r for r in per_seed if r["is_compliant_decoy"]]
    reals = [r for r in per_seed if not r["is_compliant_decoy"]]

    def _agg(rows: list[dict[str, Any]]) -> tuple[int, float, float]:
        if not rows:
            return 0, 0.0, 0.0
        passed_cnt = sum(1 for r in rows if r["passed"])
        mean_rew = sum(float(r["reward"]) for r in rows) / len(rows)
        return passed_cnt, round(passed_cnt / len(rows), 4), round(mean_rew, 4)

    all_passed, all_pass_rate, all_mean_reward = _agg(per_seed)
    decoy_passed, decoy_pass_rate, decoy_mean_reward = _agg(decoys)
    real_passed, real_pass_rate, real_mean_reward = _agg(reals)

    return {
        "baseline": "do_nothing_compliant",
        "split": split,
        "difficulty": difficulty,
        "regulation_mode": regulation_mode,
        "max_schema_retries": max_schema_retries,
        "count": n,
        "passed_count": all_passed,
        "pass_rate": all_pass_rate,
        "mean_reward": all_mean_reward,
        "decoy_count": len(decoys),
        "decoy_passed_count": decoy_passed,
        "decoy_pass_rate": decoy_pass_rate,
        "decoy_mean_reward": decoy_mean_reward,
        "real_violation_count": len(reals),
        "real_violation_passed_count": real_passed,
        "real_violation_pass_rate": real_pass_rate,
        "real_violation_mean_reward": real_mean_reward,
        "per_seed": per_seed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the single-call always-COMPLIANT do-nothing baseline on any CosmReg-Gym split."
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "ood_test", "ood_heldout_only"],
        required=True,
    )
    parser.add_argument("--count", type=int, default=120, help="Number of consecutive seeds (default: 120).")
    parser.add_argument("--seed-start", type=int, default=None, help="Optional explicit starting seed.")
    parser.add_argument(
        "--difficulty",
        choices=["small_rl", "lot_indexed_hard", "frontier_stress", "messy_compound"],
        default="messy_compound",
    )
    parser.add_argument(
        "--regulation-mode",
        choices=["raw_statute", "open_book_summary"],
        default="raw_statute",
    )
    parser.add_argument("--max-schema-retries", type=int, default=1)
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    result = run_do_nothing_baseline(
        split=args.split,
        count=args.count,
        seed_start=args.seed_start,
        difficulty=args.difficulty,
        regulation_mode=args.regulation_mode,
        max_schema_retries=args.max_schema_retries,
    )

    print(
        f"Do-nothing baseline on {result['split']}/{result['difficulty']} ({result['count']} seeds): "
        f"pass={result['passed_count']}/{result['count']} ({result['pass_rate'] * 100:.1f}%), "
        f"mean_reward={result['mean_reward']:+.4f} | "
        f"decoys ({result['decoy_count']}): pass={result['decoy_passed_count']}/{result['decoy_count']} "
        f"({result['decoy_pass_rate'] * 100:.1f}%), mean_reward={result['decoy_mean_reward']:+.4f} | "
        f"real ({result['real_violation_count']}): pass={result['real_violation_passed_count']}/{result['real_violation_count']} "
        f"({result['real_violation_pass_rate'] * 100:.1f}%), mean_reward={result['real_violation_mean_reward']:+.4f}"
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved per-seed baseline JSON -> {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
