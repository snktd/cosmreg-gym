#!/usr/bin/env python3
"""Export Qwen3.5 `reasoning_content`-formatted SFT train (500) + held-out val (50) dataset for prime-rl.

Addresses the Phase A empty-`<think>` finding without modifying the frozen v0.2.4 benchmark or the
legacy `sft_train_500_openai.jsonl` file:
- Moves oracle worked-arithmetic reasoning into `assistant["reasoning_content"]` and sets
  `assistant["content"] = ""` on every tool-calling assistant turn so `prime-rl`'s `Qwen35Renderer`
  renders `<think>\n{worked_reasoning}\n</think>\n\n<tool_call>...` with ZERO empty `<think>` blocks.
- Writes a HuggingFace `datasets.load_dataset(dir, split=...)`-compatible directory
  (`data_rl/stage3/sft_qwen35_reasoning/`) containing:
    - `train.jsonl`      (500 curriculum rows matching `SFT_CURRICULUM_SPEC`, strictly causal +1.0)
    - `validation.jsonl` (50 held-out `messy_compound` oracle traces from unused `train` seeds
                          starting at index 2000, strictly disjoint from all 500 SFT train seeds,
                          all 1,000 RL train seeds, and all val/ood_test/ood_heldout_only SKUs)
    - `manifest.json`    (row counts, seed sets, SHA-256 hashes, allergen counts, disjointness checks)

Usage:
    uv run python scripts/export_stage3_sft_qwen35.py --out-dir data_rl/stage3/sft_qwen35_reasoning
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
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from export_stage3_datasets import RL_TRAIN_CURRICULUM_SPEC, SFT_CURRICULUM_SPEC

from cosmreg.env import CosmRegEnv
from cosmreg.generator.config import GeneratorDifficulty
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.generator.splits import OOD_HOLDOUT_RULE_IDS, SplitManager
from cosmreg.rl.export import (
    collect_oracle_trajectory,
    format_trajectory_for_sft,
    verify_trajectory_causality,
)
from cosmreg.rules.engine import RuleEngine

DEFAULT_VAL_START_INDEX = 2000
DEFAULT_VAL_COUNT = 50
# Pinned v0.2.4 / commit 735fd91 canonical SHA-256 digests for RunPod dataset regeneration checks
EXPECTED_TRAIN_SHA256 = "697951fa24daad68eb26ce99d28a8b78d76288aca1b451093d76370f27de3786"
EXPECTED_VAL_SHA256 = "93fe08b123e3f0c8d3ba6557ba5691874ece5de3d990257f64871dcf977ce9da"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_openai_row_to_reasoning_content(row: dict[str, Any]) -> dict[str, Any]:
    """Convert an OpenAI SFT row so assistant reasoning lives in `reasoning_content` (not `content`)."""
    converted_messages: list[dict[str, Any]] = []
    for msg in row.get("messages") or []:
        mc = dict(msg)
        if mc.get("role") == "assistant":
            thought = mc.get("reasoning_content")
            if thought is None:
                thought = str(mc.get("content") or "")
            mc["reasoning_content"] = str(thought)
            mc["content"] = ""
        converted_messages.append(mc)

    return {
        "scenario_id": row["scenario_id"],
        "format": "openai_reasoning_content",
        "tools": row["tools"],
        "messages": converted_messages,
        "metadata": dict(row.get("metadata") or {}),
    }


def _collect_forbidden_eval_and_rl_sets(
    engine: RuleEngine,
    *,
    rl_train_spec: Sequence[tuple[GeneratorDifficulty, int, int]] = RL_TRAIN_CURRICULUM_SPEC,
    val_count: int = 120,
    ood_count: int = 120,
    ood_ho_count: int = 120,
) -> tuple[frozenset[str], frozenset[int], frozenset[str]]:
    """Compute exact frozen eval SKUs plus RL-train seeds/SKUs so held-out SFT val is 100% disjoint."""
    ood_skus: set[str] = set()
    for split_name, cnt in (("ood_test", ood_count), ("ood_heldout_only", ood_ho_count)):
        gen = CosmRegScenarioGenerator(
            rule_engine=engine,
            default_difficulty="messy_compound",
            default_split=split_name,  # type: ignore[arg-type]
        )
        for idx in range(cnt):
            seed = SplitManager.resolve_seed(split_name, idx)  # type: ignore[arg-type]
            sc = gen.generate(seed=seed, difficulty="messy_compound", split=split_name)  # type: ignore[arg-type]
            if sc.sku:
                ood_skus.add(sc.sku)

    eval_skus = set(ood_skus)
    val_gen = CosmRegScenarioGenerator(
        rule_engine=engine, default_difficulty="messy_compound", default_split="val"
    )
    collected_val = 0
    idx = 0
    while collected_val < val_count:
        seed = SplitManager.resolve_seed("val", idx)
        idx += 1
        sc = val_gen.generate(seed=seed, difficulty="messy_compound", split="val")
        if sc.sku and sc.sku in ood_skus:
            continue
        if sc.sku:
            eval_skus.add(sc.sku)
        collected_val += 1

    rl_train_seeds: set[int] = set()
    rl_train_skus: set[str] = set()
    for difficulty, start_idx, cnt in rl_train_spec:
        gen = CosmRegScenarioGenerator(
            rule_engine=engine, default_difficulty=difficulty, default_split="train"
        )
        collected = 0
        idx = start_idx
        while collected < cnt:
            seed = SplitManager.resolve_seed("train", idx)
            idx += 1
            if seed in rl_train_seeds:
                continue
            sc = gen.generate(seed=seed, difficulty=difficulty, split="train")
            if sc.sku and sc.sku in ood_skus:
                continue
            rl_train_seeds.add(seed)
            if sc.sku:
                rl_train_skus.add(sc.sku)
            collected += 1

    return frozenset(ood_skus), frozenset(rl_train_seeds), frozenset(eval_skus | rl_train_skus)


def _export_split_jsonl(
    out_path: Path,
    *,
    engine: RuleEngine,
    spec: Sequence[tuple[GeneratorDifficulty, int, int]],
    forbidden_seeds: frozenset[int],
    forbidden_skus: frozenset[str],
    dedupe_skus_within_split: bool = False,
) -> tuple[dict[str, Any], set[int], set[str]]:
    verdict_counts: Counter[str] = Counter()
    diff_counts: Counter[str] = Counter()
    total_turns = 0
    total_calls = 0
    total_rows = 0
    allergen_rows = 0
    decoy_rows = 0
    skipped_seed_collisions = 0
    skipped_sku_collisions = 0
    used_seeds: set[int] = set()
    used_skus: set[str] = set()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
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
                if seed in used_seeds or seed in forbidden_seeds:
                    skipped_seed_collisions += 1
                    continue
                scenario, plan = gen.generate_with_plan(seed, difficulty=difficulty, split="train")
                if scenario.sku and (
                    scenario.sku in forbidden_skus
                    or (dedupe_skus_within_split and scenario.sku in used_skus)
                ):
                    skipped_sku_collisions += 1
                    continue
                if plan.ood_family is not None or any(
                    rid in OOD_HOLDOUT_RULE_IDS for rid in scenario.expected_summary.expected_rule_ids
                ):
                    raise RuntimeError(
                        f"OOD holdout rule leaked into train seed={seed} ({scenario.scenario_id})"
                    )

                traj = collect_oracle_trajectory(env, scenario, plan=plan)
                if not traj.verification.passed or float(traj.verification.reward) < 1.0:
                    raise RuntimeError(
                        f"Oracle trajectory did not score +1.0 on seed={seed}: "
                        f"passed={traj.verification.passed}, reward={traj.verification.reward}"
                    )
                c_errs = verify_trajectory_causality(
                    traj.tool_history, initial_user_prompt=traj.user_prompt
                )
                if c_errs:
                    raise RuntimeError(f"Causality violation on seed={seed}: {c_errs[:2]}")

                oai_row = format_trajectory_for_sft(
                    traj, fmt="openai", difficulty=difficulty, split="train"
                )
                oai_row["metadata"]["sku"] = scenario.sku
                oai_row["metadata"]["vendors"] = sorted(
                    {e.vendor for e in scenario.supplier_catalog if e.vendor}
                )
                oai_row["metadata"]["is_compliant_decoy"] = bool(scenario.is_compliant_decoy)
                qwen_row = convert_openai_row_to_reasoning_content(oai_row)

                # Sanity check every assistant turn has non-empty reasoning_content and empty content
                for amsg in (m for m in qwen_row["messages"] if m.get("role") == "assistant"):
                    rc = amsg.get("reasoning_content")
                    if not isinstance(rc, str) or len(rc.strip()) < 20:
                        raise RuntimeError(f"Empty reasoning_content in {scenario.scenario_id}")
                    if amsg.get("content") != "":
                        raise RuntimeError(f"Expected content=='' in {scenario.scenario_id}")

                fh.write(json.dumps(qwen_row, ensure_ascii=False) + "\n")

                used_seeds.add(seed)
                if scenario.sku:
                    used_skus.add(scenario.sku)
                tm = traj.verification.trajectory_metrics
                total_turns += tm.turns_used if tm else 0
                total_calls += tm.total_tool_calls if tm else 0
                verdict_counts[scenario.expected_summary.overall_verdict.value] += 1
                diff_counts[difficulty] += 1
                if scenario.is_compliant_decoy:
                    decoy_rows += 1
                if "EU_ANNEX_III_ALLERGEN_DISCLOSURE" in scenario.expected_summary.expected_rule_ids:
                    allergen_rows += 1
                total_rows += 1
                collected += 1

    meta = {
        "path": out_path.name,
        "count": total_rows,
        "sha256": _sha256_file(out_path),
        "seed_min": min(used_seeds) if used_seeds else None,
        "seed_max": max(used_seeds) if used_seeds else None,
        "difficulty_counts": dict(diff_counts),
        "verdict_counts": dict(verdict_counts),
        "decoy_rows": decoy_rows,
        "real_violation_rows": total_rows - decoy_rows,
        "allergen_violation_rows": allergen_rows,
        "mean_turns": round(total_turns / total_rows, 2) if total_rows else 0.0,
        "mean_tool_calls": round(total_calls / total_rows, 2) if total_rows else 0.0,
        "skipped_seed_collisions": skipped_seed_collisions,
        "skipped_sku_collisions": skipped_sku_collisions,
    }
    return meta, used_seeds, used_skus


def export_qwen35_sft_dataset(
    out_dir: Path,
    *,
    train_spec: Sequence[tuple[GeneratorDifficulty, int, int]] = SFT_CURRICULUM_SPEC,
    val_count: int = DEFAULT_VAL_COUNT,
    val_start_index: int = DEFAULT_VAL_START_INDEX,
    rl_train_spec: Sequence[tuple[GeneratorDifficulty, int, int]] = RL_TRAIN_CURRICULUM_SPEC,
    eval_split_count: int = 120,
) -> dict[str, Any]:
    """Export prime-rl-compatible `train.jsonl` + held-out `validation.jsonl` using `reasoning_content`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = RuleEngine()

    ood_skus, rl_train_seeds, all_rl_and_eval_skus = _collect_forbidden_eval_and_rl_sets(
        engine,
        rl_train_spec=rl_train_spec,
        val_count=eval_split_count,
        ood_count=eval_split_count,
        ood_ho_count=eval_split_count,
    )

    # 1. Train split: exact same 500 seeds as sft_train_500_openai.jsonl (only skipping OOD SKUs)
    train_meta, train_seeds, train_skus = _export_split_jsonl(
        out_dir / "train.jsonl",
        engine=engine,
        spec=train_spec,
        forbidden_seeds=frozenset(),
        forbidden_skus=ood_skus,
        dedupe_skus_within_split=False,
    )

    # 2. Held-out validation split: 50 messy_compound oracle traces from unused train seeds
    # strictly disjoint from SFT train, RL train, and all eval splits (val/ood_test/ood_heldout_only)
    val_meta, val_seeds, val_skus = _export_split_jsonl(
        out_dir / "validation.jsonl",
        engine=engine,
        spec=[("messy_compound", val_start_index, val_count)],
        forbidden_seeds=frozenset(train_seeds | rl_train_seeds),
        forbidden_skus=frozenset(train_skus | all_rl_and_eval_skus),
        dedupe_skus_within_split=True,
    )

    assert not (train_seeds & val_seeds), "Train/val SFT seed overlap detected!"
    assert not (rl_train_seeds & val_seeds), "RL-train/SFT-val seed overlap detected!"
    assert not (train_skus & val_skus), "Train/val SFT SKU overlap detected!"
    assert not (all_rl_and_eval_skus & val_skus), "Eval/RL-train SKU leaked into SFT val!"

    manifest: dict[str, Any] = {
        "cosmreg_version": "0.2.4",
        "format": "openai_reasoning_content",
        "regulation_mode": "raw_statute",
        "train": train_meta,
        "validation": val_meta,
        "disjointness_verified": {
            "train_vs_val_seed_overlap": 0,
            "rl_train_vs_val_seed_overlap": 0,
            "train_vs_val_sku_overlap": 0,
            "eval_and_rl_vs_val_sku_overlap": 0,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export prime-rl-ready Qwen3.5 reasoning_content SFT train (500) + "
            "held-out messy_compound validation (50) JSONL files."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data_rl/stage3/sft_qwen35_reasoning"),
        help="Gitignored output directory (default: data_rl/stage3/sft_qwen35_reasoning)",
    )
    parser.add_argument("--val-count", type=int, default=DEFAULT_VAL_COUNT)
    parser.add_argument("--val-start-index", type=int, default=DEFAULT_VAL_START_INDEX)
    parser.add_argument(
        "--verify-expected-sha256",
        action="store_true",
        help="Fail fast (exit 2) unless exported train.jsonl and validation.jsonl match pinned v0.2.4 SHA-256 hashes.",
    )
    parser.add_argument("--expected-train-sha256", default=None)
    parser.add_argument("--expected-val-sha256", default=None)
    args = parser.parse_args(argv)

    manifest = export_qwen35_sft_dataset(
        args.out_dir,
        val_count=args.val_count,
        val_start_index=args.val_start_index,
    )
    tr = manifest["train"]
    va = manifest["validation"]
    print(f"Exported Qwen3.5 reasoning_content SFT dataset -> {args.out_dir}/manifest.json")
    print(
        f"  train.jsonl:      {tr['count']} rows (seeds {tr['seed_min']}..{tr['seed_max']}, "
        f"allergen={tr['allergen_violation_rows']}, decoy={tr['decoy_rows']}, sha256={tr['sha256']})"
    )
    print(
        f"  validation.jsonl: {va['count']} rows (seeds {va['seed_min']}..{va['seed_max']}, "
        f"allergen={va['allergen_violation_rows']}, decoy={va['decoy_rows']}, sha256={va['sha256']})"
    )

    exp_tr = args.expected_train_sha256 or (
        EXPECTED_TRAIN_SHA256 if args.verify_expected_sha256 else None
    )
    exp_va = args.expected_val_sha256 or (
        EXPECTED_VAL_SHA256 if args.verify_expected_sha256 else None
    )
    mismatches: list[str] = []
    if exp_tr and tr["sha256"] != exp_tr:
        mismatches.append(f"train.jsonl sha256={tr['sha256']} != expected={exp_tr}")
    if exp_va and va["sha256"] != exp_va:
        mismatches.append(f"validation.jsonl sha256={va['sha256']} != expected={exp_va}")
    if mismatches:
        print("ERROR: SHA-256 verification failed: " + "; ".join(mismatches), file=sys.stderr)
        return 2
    if exp_tr or exp_va:
        print("OK: Verified exact SHA-256 match for exported train.jsonl and validation.jsonl.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
