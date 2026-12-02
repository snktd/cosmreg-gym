#!/usr/bin/env python3
"""Stage 3 (Phase 3.1) CPU-only curriculum dataset exporter for CosmReg-Gym v0.2.3.

Exports strictly disjoint, verified RL and SFT datasets into gitignored `data_rl/stage3/`:
- 500 strictly causal +1.0 SFT warm-start trajectories (train split ONLY) using the flattened
  `submit_audit` schema with explicit worked Decimal arithmetic reasoning on every assistant turn:
    150 small_rl (train 0..149) + 150 lot_indexed_hard (train 150..299) + 200 messy_compound (train 300..499)
    in both OpenAI tool-calling JSONL and ChatML JSONL formats.
- RL rollout prompt sets:
    - rl_train_1000.jsonl:    250 small_rl (0..249) + 350 lot_indexed_hard (250..599) + 400 messy_compound (600..999)
    - rl_val_120.jsonl:       120 frozen v0.2.3 messy_compound (val 0..119, seeds 100000..100119)
    - rl_ood_test_120.jsonl:  120 frozen v0.2.3 messy_compound (ood_test 0..119, seeds 200000..200119; 30 per OOD family)

Usage:
    uv run python scripts/export_stage3_datasets.py --out-dir data_rl/stage3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cosmreg.env import CosmRegEnv
from cosmreg.generator.config import GeneratorDifficulty, SplitName, get_difficulty_preset
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.generator.splits import SplitManager
from cosmreg.rl.export import (
    collect_oracle_trajectory,
    format_trajectory_for_sft,
)
from cosmreg.rules.engine import RuleEngine

SFT_CURRICULUM_SPEC: tuple[tuple[GeneratorDifficulty, int, int], ...] = (
    ("small_rl", 0, 150),
    ("lot_indexed_hard", 150, 150),
    ("messy_compound", 300, 200),
)

RL_TRAIN_CURRICULUM_SPEC: tuple[tuple[GeneratorDifficulty, int, int], ...] = (
    ("small_rl", 0, 250),
    ("lot_indexed_hard", 250, 350),
    ("messy_compound", 600, 400),
)

RL_VAL_120_SPEC: tuple[tuple[GeneratorDifficulty, int, int], ...] = (
    ("messy_compound", 0, 120),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _export_sft_curriculum(
    out_dir: Path,
    *,
    engine: RuleEngine,
    spec: Sequence[tuple[GeneratorDifficulty, int, int]] = SFT_CURRICULUM_SPEC,
    forbidden_skus: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    openai_path = out_dir / "sft_train_500_openai.jsonl"
    chatml_path = out_dir / "sft_train_500_chatml.jsonl"
    verdict_counts: Counter[str] = Counter()
    diff_counts: Counter[str] = Counter()
    total_turns = 0
    total_calls = 0
    total_rows = 0
    skipped_sku_collisions = 0
    used_seeds: set[int] = set()

    with (
        openai_path.open("w", encoding="utf-8") as fh_oai,
        chatml_path.open("w", encoding="utf-8") as fh_chatml,
    ):
        for difficulty, start_idx, count in spec:
            gen = CosmRegScenarioGenerator(
                rule_engine=engine,
                default_difficulty=difficulty,
                default_split="train",
            )
            env = CosmRegEnv.gate3(
                difficulty=difficulty,
                split="train",
                rule_engine=engine,
                regulation_mode="raw_statute",
            )
            collected = 0
            idx = start_idx
            while collected < count:
                seed = SplitManager.resolve_seed("train", idx)
                idx += 1
                if seed in used_seeds:
                    continue
                scenario, plan = gen.generate_with_plan(seed, difficulty=difficulty, split="train")
                if scenario.sku and scenario.sku in forbidden_skus:
                    skipped_sku_collisions += 1
                    continue
                used_seeds.add(seed)
                traj = collect_oracle_trajectory(env, scenario, plan=plan)

                oai_row = format_trajectory_for_sft(
                    traj, fmt="openai", difficulty=difficulty, split="train"
                )
                oai_row["metadata"]["sku"] = scenario.sku
                oai_row["metadata"]["vendors"] = sorted(
                    {e.vendor for e in scenario.supplier_catalog if e.vendor}
                )
                chatml_row = format_trajectory_for_sft(
                    traj, fmt="chatml", difficulty=difficulty, split="train"
                )
                chatml_row["metadata"]["sku"] = scenario.sku
                chatml_row["metadata"]["vendors"] = list(oai_row["metadata"]["vendors"])

                fh_oai.write(json.dumps(oai_row, ensure_ascii=False) + "\n")
                fh_chatml.write(json.dumps(chatml_row, ensure_ascii=False) + "\n")

                tm = traj.verification.trajectory_metrics
                total_turns += tm.turns_used if tm else 0
                total_calls += tm.total_tool_calls if tm else 0
                verdict_counts[scenario.expected_summary.overall_verdict.value] += 1
                diff_counts[difficulty] += 1
                total_rows += 1
                collected += 1

    return {
        "count": total_rows,
        "openai_path": openai_path.name,
        "openai_sha256": _sha256_file(openai_path),
        "chatml_path": chatml_path.name,
        "chatml_sha256": _sha256_file(chatml_path),
        "difficulty_counts": dict(diff_counts),
        "verdict_counts": dict(verdict_counts),
        "mean_turns": round(total_turns / total_rows, 2) if total_rows else 0.0,
        "mean_tool_calls": round(total_calls / total_rows, 2) if total_rows else 0.0,
        "skipped_sku_collisions": skipped_sku_collisions,
    }


def _export_rl_jsonl(
    out_path: Path,
    *,
    split: SplitName,
    spec: Sequence[tuple[GeneratorDifficulty, int, int]],
    engine: RuleEngine,
    forbidden_skus: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], set[str]]:
    verdict_counts: Counter[str] = Counter()
    diff_counts: Counter[str] = Counter()
    total_rows = 0
    skipped_sku_collisions = 0
    used_seeds: set[int] = set()
    emitted_skus: set[str] = set()

    with out_path.open("w", encoding="utf-8") as fh:
        for difficulty, start_idx, count in spec:
            preset = get_difficulty_preset(difficulty)
            gen = CosmRegScenarioGenerator(
                rule_engine=engine,
                default_difficulty=difficulty,
                default_split=split,
            )
            env = CosmRegEnv.gate3(
                difficulty=difficulty,
                split=split,
                rule_engine=engine,
                regulation_mode="raw_statute",
            )
            collected = 0
            idx = start_idx
            while collected < count:
                seed = SplitManager.resolve_seed(split, idx)
                idx += 1
                if seed in used_seeds:
                    continue
                scenario, plan = gen.generate_with_plan(seed, difficulty=difficulty, split=split)
                if scenario.sku and scenario.sku in forbidden_skus:
                    skipped_sku_collisions += 1
                    continue
                used_seeds.add(seed)
                if scenario.sku:
                    emitted_skus.add(scenario.sku)
                env._scenarios_by_id[scenario.scenario_id] = scenario
                obs, info = env.reset(scenario_id=scenario.scenario_id)
                vendors = sorted({e.vendor for e in scenario.supplier_catalog if e.vendor})
                row = {
                    "scenario_id": scenario.scenario_id,
                    "seed": seed,
                    "split": split,
                    "difficulty": difficulty,
                    "sku": scenario.sku,
                    "archetype": plan.archetype,
                    "ood_family": plan.ood_family,
                    "system_prompt": obs.system_prompt,
                    "user_prompt": obs.user_prompt,
                    "tools": env.get_tool_definitions(),
                    "info": {
                        "seed": seed,
                        "split": split,
                        "difficulty": difficulty,
                        "scenario_id": scenario.scenario_id,
                        "sku": scenario.sku,
                        "vendors": vendors,
                        "regulation_mode": "raw_statute",
                        "archetype": plan.archetype,
                        "ood_family": plan.ood_family,
                        "expected_verdict": scenario.expected_summary.overall_verdict.value,
                        "expected_rule_ids": list(scenario.expected_summary.expected_rule_ids),
                        "optimal_turns": scenario.optimal_turns,
                        "max_turns": preset.max_turns,
                        "max_tool_calls": preset.max_tool_calls,
                        "mounted_document_count": info.get("mounted_document_count"),
                    },
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                verdict_counts[scenario.expected_summary.overall_verdict.value] += 1
                diff_counts[difficulty] += 1
                total_rows += 1
                collected += 1

    return (
        {
            "count": total_rows,
            "path": out_path.name,
            "sha256": _sha256_file(out_path),
            "split": split,
            "difficulty_counts": dict(diff_counts),
            "verdict_counts": dict(verdict_counts),
            "skipped_sku_collisions": skipped_sku_collisions,
        },
        emitted_skus,
    )


def export_all_stage3_datasets(
    out_dir: Path,
    *,
    sft_spec: Sequence[tuple[GeneratorDifficulty, int, int]] = SFT_CURRICULUM_SPEC,
    rl_train_spec: Sequence[tuple[GeneratorDifficulty, int, int]] = RL_TRAIN_CURRICULUM_SPEC,
    rl_val_120_spec: Sequence[tuple[GeneratorDifficulty, int, int]] = RL_VAL_120_SPEC,
    rl_ood_count: int = 120,
    rl_ood_heldout_only_count: int = 120,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = RuleEngine()

    # Export frozen ood_test and ood_heldout_only FIRST so their exact SKUs are guaranteed excluded from train/val
    ood_meta, ood_skus = _export_rl_jsonl(
        out_dir / "rl_ood_test_120.jsonl",
        split="ood_test",
        spec=[("messy_compound", 0, rl_ood_count)],
        engine=engine,
    )
    ood_ho_meta, ood_ho_skus = _export_rl_jsonl(
        out_dir / "rl_ood_heldout_only_120.jsonl",
        split="ood_heldout_only",
        spec=[("messy_compound", 0, rl_ood_heldout_only_count)],
        engine=engine,
    )
    forbidden = frozenset(ood_skus | ood_ho_skus)

    rl_train_meta, _ = _export_rl_jsonl(
        out_dir / "rl_train_1000.jsonl",
        split="train",
        spec=rl_train_spec,
        engine=engine,
        forbidden_skus=forbidden,
    )
    rl_val_120_meta, _ = _export_rl_jsonl(
        out_dir / "rl_val_120.jsonl",
        split="val",
        spec=rl_val_120_spec,
        engine=engine,
        forbidden_skus=forbidden,
    )

    ood_meta["provenance"] = (
        f"Freezes v0.2.4 ood_test seeds 200000..{200000 + rl_ood_count - 1} "
        f"(30 per OOD holdout family when count=120; first 30 match benchmarks/v0.2.2/ and v0.2.3/)"
    )
    ood_ho_meta["provenance"] = (
        f"Freezes v0.2.4 ood_heldout_only seeds 300000..{300000 + rl_ood_heldout_only_count - 1} "
        f"(30 per OOD holdout family; Axis 2 allergens and Axis 3 US MoCRA/claims held strictly compliant)"
    )
    manifest: dict[str, Any] = {
        "cosmreg_version": "0.2.4",
        "regulation_mode": "raw_statute",
        "sft_train": _export_sft_curriculum(
            out_dir, engine=engine, spec=sft_spec, forbidden_skus=forbidden
        ),
        "rl_train": rl_train_meta,
        "rl_val_120": rl_val_120_meta,
        "rl_ood_test_120": ood_meta,
        "rl_ood_heldout_only_120": ood_ho_meta,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export disjoint Stage 3 curriculum SFT (500) + RL "
            "(1000 train / 120 val / 120 ood_test / 120 ood_heldout_only) datasets."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data_rl/stage3"),
        help="Gitignored output directory (default: data_rl/stage3)",
    )
    args = parser.parse_args(argv)
    manifest = export_all_stage3_datasets(args.out_dir)
    print(f"Exported Stage 3 datasets -> {args.out_dir}/manifest.json")
    print(f"  SFT train:            {manifest['sft_train']['count']} causal +1.0 reasoned trajectories ({manifest['sft_train']['difficulty_counts']})")
    print(f"  RL train:             {manifest['rl_train']['count']} prompts ({manifest['rl_train']['difficulty_counts']})")
    print(f"  RL val (120):         {manifest['rl_val_120']['count']} frozen v0.2.4 messy_compound prompts (seeds 100000..100119)")
    print(f"  RL ood_test (120):    {manifest['rl_ood_test_120']['count']} frozen v0.2.4 messy_compound prompts (seeds 200000..200119)")
    print(f"  RL ood_heldout_only:  {manifest['rl_ood_heldout_only_120']['count']} frozen v0.2.4 Axis-1-only OOD prompts (seeds 300000..300119)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
