#!/usr/bin/env python3
"""Automated Stage 3 Dataset Leakage & Causality Auditor for CosmReg-Gym.

Verifies ZERO leakage between train/val datasets (SFT + RL) and the frozen ood_test holdout:
1. Seed disjointness (0 seed overlap between train/val and ood_test; train seeds < 100000, val in [100000, 199999], ood_test >= 200000)
2. SKU disjointness (0 SKU overlap between train/val and ood_test)
3. Vendor pool disjointness (0 OOD_TEST_VENDORS in train/val; 0 TRAIN_VAL_VENDORS in ood_test)
4. 4 OOD holdout rule family isolation:
   EU_ANNEX_V_12A, EU_ANNEX_VI_4 (+ EU_ANNEX_VI_4_LABEL), US_FDA_M020_COMBO, EU_ANNEX_III_KOJIC_ACID
   — ZERO occurrences in train/val (rules or text keywords), FULL 4/4 coverage in ood_test
5. SFT strict causality & reward=+1.0 verification across all OpenAI-format SFT trajectories.

Usage:
    uv run python scripts/audit_stage3_datasets.py --data-dir data_rl/stage3
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cosmreg.env import ToolCallRecord
from cosmreg.generator.splits import ALL_OOD_FAMILIES, OOD_HOLDOUT_RULE_IDS
from cosmreg.generator.templates import OOD_VENDORS as OOD_TEST_VENDORS
from cosmreg.generator.templates import TRAIN_VAL_VENDORS
from cosmreg.rl.export import verify_trajectory_causality

_OOD_TEXT_KEYWORDS: tuple[str, ...] = (
    "propylparaben",
    "butylparaben",
    "benzophenone-3",
    "oxybenzone",
    "kojic acid",
    "avobenzone",
    "butyl methoxydibenzoylmethane",
)


@dataclass
class LeakageAuditReport:
    passed: bool
    train_seed_count: int = 0
    val_seed_count: int = 0
    ood_seed_count: int = 0
    ood_heldout_only_seed_count: int = 0
    sft_trajectory_count: int = 0
    sft_causality_checked: int = 0
    ood_rule_counts: dict[str, int] = field(default_factory=dict)
    ood_family_counts: dict[str, int] = field(default_factory=dict)
    ood_heldout_only_family_counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _reconstruct_tool_history_from_openai_sft(row: dict[str, Any]) -> tuple[str, list[ToolCallRecord]]:
    """Reconstruct turn-indexed ToolCallRecords from an OpenAI SFT row for verify_trajectory_causality."""
    messages = row.get("messages", [])
    user_prompt = ""
    records: list[ToolCallRecord] = []
    call_lookup: dict[str, ToolCallRecord] = {}
    turn_num = 0

    for msg in messages:
        role = msg.get("role")
        if role == "user" and not user_prompt:
            user_prompt = str(msg.get("content", ""))
        elif role == "assistant" and msg.get("tool_calls"):
            turn_num += 1
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                cid = str(tc.get("id", ""))
                raw_args = fn.get("arguments", "{}")
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                rec = ToolCallRecord(
                    turn=turn_num,
                    call_id=cid,
                    tool_name=str(fn.get("name", "")),
                    arguments=args,
                    result={},
                    is_error=False,
                )
                records.append(rec)
                if cid:
                    call_lookup[cid] = rec
        elif role == "tool":
            cid = str(msg.get("tool_call_id", ""))
            raw_content = msg.get("content", "{}")
            res = json.loads(raw_content) if isinstance(raw_content, str) else dict(raw_content)
            if cid in call_lookup:
                call_lookup[cid].result = res
    return user_prompt, records


def audit_stage3_directory(data_dir: Path) -> LeakageAuditReport:
    """Audit all Stage 3 SFT and RL JSONL files in `data_dir` for zero leakage and strict causality."""
    report = LeakageAuditReport(passed=False)
    required_files = (
        "sft_train_500_openai.jsonl",
        "rl_train_1000.jsonl",
        "rl_val_120.jsonl",
        "rl_ood_test_120.jsonl",
        "rl_ood_heldout_only_120.jsonl",
    )
    for fname in required_files:
        if not (data_dir / fname).is_file():
            report.errors.append(f"Missing required Stage 3 dataset file: {data_dir / fname}")
    if report.errors:
        return report

    sft_rows = _read_jsonl(data_dir / "sft_train_500_openai.jsonl")
    rl_train_rows = _read_jsonl(data_dir / "rl_train_1000.jsonl")
    rl_val_rows = _read_jsonl(data_dir / "rl_val_120.jsonl")
    rl_ood_rows = _read_jsonl(data_dir / "rl_ood_test_120.jsonl")
    rl_ood_ho_rows = _read_jsonl(data_dir / "rl_ood_heldout_only_120.jsonl")

    train_val_seeds: set[int] = set()
    train_seeds: set[int] = set()
    val_seeds: set[int] = set()
    ood_seeds: set[int] = set()
    ood_ho_seeds: set[int] = set()

    train_val_skus: set[str] = set()
    ood_skus: set[str] = set()

    train_val_vendors: set[str] = set()
    ood_vendors: set[str] = set()

    ood_vendor_set = set(OOD_TEST_VENDORS)
    tv_vendor_set = set(TRAIN_VAL_VENDORS)

    # 1. Audit SFT train trajectories
    report.sft_trajectory_count = len(sft_rows)
    for idx, row in enumerate(sft_rows):
        meta = row.get("metadata", {})
        seed = meta.get("seed")
        split = meta.get("split")
        if split != "train":
            report.errors.append(f"SFT row {idx}: expected split='train', got {split!r}")
        if not isinstance(seed, int) or not (0 <= seed < 100_000):
            report.errors.append(f"SFT row {idx}: seed {seed!r} outside train range [0, 99999]")
        else:
            train_seeds.add(seed)
            train_val_seeds.add(seed)

        sku = meta.get("sku")
        if isinstance(sku, str) and sku:
            train_val_skus.add(sku)

        for v in meta.get("vendors") or []:
            train_val_vendors.add(str(v))

        if meta.get("ood_family") is not None:
            report.errors.append(f"SFT row {idx} ({row.get('scenario_id')}): non-null ood_family={meta.get('ood_family')!r}")

        for rid in meta.get("expected_rule_ids") or []:
            if rid in OOD_HOLDOUT_RULE_IDS:
                report.errors.append(
                    f"SFT row {idx} ({row.get('scenario_id')}): OOD holdout rule {rid!r} leaked into SFT train"
                )

        if not meta.get("passed") or float(meta.get("reward", 0.0)) < 1.0:
            report.errors.append(
                f"SFT row {idx} ({row.get('scenario_id')}): expected passed=True & reward=+1.0, "
                f"got passed={meta.get('passed')}, reward={meta.get('reward')}"
            )

        # Text-level OOD keyword & OOD vendor leak check across prompts, QMS docs, and assistant supervision
        # (exclude `lookup_regulation` tool responses, which query the shared 48-rule statutory library)
        non_reg_msgs = [
            m
            for m in row.get("messages", [])
            if not (m.get("role") == "tool" and m.get("name") == "lookup_regulation")
        ]
        msg_blob = json.dumps(non_reg_msgs, ensure_ascii=False).lower()
        for kw in _OOD_TEXT_KEYWORDS:
            if kw in msg_blob:
                report.errors.append(
                    f"SFT row {idx} ({row.get('scenario_id')}): OOD keyword {kw!r} leaked into SFT transcript"
                )
        for ov in ood_vendor_set:
            if ov.lower() in msg_blob:
                report.errors.append(
                    f"SFT row {idx} ({row.get('scenario_id')}): OOD vendor {ov!r} leaked into SFT transcript"
                )
        assistant_blob = json.dumps(
            [m for m in row.get("messages", []) if m.get("role") == "assistant"],
            ensure_ascii=False,
        )
        for rid in OOD_HOLDOUT_RULE_IDS:
            if rid in assistant_blob:
                report.errors.append(
                    f"SFT row {idx} ({row.get('scenario_id')}): OOD rule_id {rid!r} leaked into assistant supervision"
                )

        # Strict turn-by-turn causality verification
        user_prompt, tool_history = _reconstruct_tool_history_from_openai_sft(row)
        c_errs = verify_trajectory_causality(tool_history, initial_user_prompt=user_prompt)
        report.sft_causality_checked += 1
        if c_errs:
            report.errors.append(
                f"SFT row {idx} ({row.get('scenario_id')}): causality violations: {c_errs[:2]}"
            )

        # Verify 100% of SFT assistant turns contain non-empty reasoning & final submit_audit shows worked math
        assistant_msgs = [m for m in row.get("messages", []) if m.get("role") == "assistant"]
        if not assistant_msgs:
            report.errors.append(f"SFT row {idx} ({row.get('scenario_id')}): no assistant messages")
        for a_idx, amsg in enumerate(assistant_msgs, start=1):
            content = amsg.get("content")
            if not isinstance(content, str) or len(content.strip()) < 20:
                report.errors.append(
                    f"SFT row {idx} ({row.get('scenario_id')}) assistant turn {a_idx}: "
                    "missing or empty reasoning text"
                )
            tcalls = amsg.get("tool_calls") or []
            for tc in tcalls:
                fn = tc.get("function") or {}
                if fn.get("name") == "submit_audit":
                    c_str = str(content or "")
                    if "=" not in c_str or "Worked Concentration" not in c_str:
                        report.errors.append(
                            f"SFT row {idx} ({row.get('scenario_id')}): submit_audit turn missing "
                            "explicit worked arithmetic reasoning"
                        )
                    raw_sub = fn.get("arguments", "{}")
                    sub_args = json.loads(raw_sub) if isinstance(raw_sub, str) else dict(raw_sub)
                    if "audit" in sub_args or "scenario_id" in sub_args or "overall_verdict" not in sub_args:
                        report.errors.append(
                            f"SFT row {idx} ({row.get('scenario_id')}): submit_audit arguments must be "
                            f"flattened top-level fields without 'audit' or 'scenario_id' (got keys={sorted(sub_args)})"
                        )

    # 2. Audit RL train & val rows
    for label, rows, lo, hi, target_set in (
        ("rl_train", rl_train_rows, 0, 99_999, train_seeds),
        ("rl_val", rl_val_rows, 100_000, 199_999, val_seeds),
    ):
        for idx, row in enumerate(rows):
            info = row.get("info", {})
            seed = row.get("seed")
            if not isinstance(seed, int) or not (lo <= seed <= hi):
                report.errors.append(f"{label}[{idx}]: seed {seed!r} outside [{lo}, {hi}]")
            else:
                target_set.add(seed)
                train_val_seeds.add(seed)

            sku = row.get("sku") or info.get("sku")
            if isinstance(sku, str) and sku:
                train_val_skus.add(sku)
            for v in info.get("vendors") or []:
                train_val_vendors.add(str(v))

            if row.get("ood_family") is not None or info.get("ood_family") is not None:
                report.errors.append(f"{label}[{idx}] ({row.get('scenario_id')}): OOD family present in {label}")
            for rid in info.get("expected_rule_ids") or []:
                if rid in OOD_HOLDOUT_RULE_IDS:
                    report.errors.append(
                        f"{label}[{idx}] ({row.get('scenario_id')}): OOD holdout rule {rid!r} leaked into {label}"
                    )
            prompt_low = str(row.get("user_prompt", "")).lower()
            for kw in _OOD_TEXT_KEYWORDS:
                if kw in prompt_low:
                    report.errors.append(
                        f"{label}[{idx}] ({row.get('scenario_id')}): OOD keyword {kw!r} in user_prompt"
                    )

    # 3. Audit RL ood_test rows
    ood_rule_counts: Counter[str] = Counter()
    ood_family_counts: Counter[str] = Counter()
    for idx, row in enumerate(rl_ood_rows):
        info = row.get("info", {})
        seed = row.get("seed")
        if not isinstance(seed, int) or not (200_000 <= seed <= 209_999):
            report.errors.append(
                f"rl_ood_test[{idx}]: seed {seed!r} outside ood_test range [200000, 209999]"
            )
        else:
            ood_seeds.add(seed)

        sku = row.get("sku") or info.get("sku")
        if isinstance(sku, str) and sku:
            ood_skus.add(sku)
        for v in info.get("vendors") or []:
            ood_vendors.add(str(v))

        fam = row.get("ood_family") or info.get("ood_family")
        if fam:
            ood_family_counts[str(fam)] += 1
        for rid in info.get("expected_rule_ids") or []:
            if rid in OOD_HOLDOUT_RULE_IDS:
                ood_rule_counts[str(rid)] += 1

    # 3b. Audit RL ood_heldout_only rows (Axis 2 & Axis 3 strictly compliant; ONLY 4 OOD statutes vary)
    ood_ho_rule_counts: Counter[str] = Counter()
    ood_ho_family_counts: Counter[str] = Counter()
    for idx, row in enumerate(rl_ood_ho_rows):
        info = row.get("info", {})
        seed = row.get("seed")
        if not isinstance(seed, int) or not (300_000 <= seed <= 309_999):
            report.errors.append(
                f"rl_ood_heldout_only[{idx}]: seed {seed!r} outside ood_heldout_only range [300000, 309999]"
            )
        else:
            ood_ho_seeds.add(seed)

        sku = row.get("sku") or info.get("sku")
        if isinstance(sku, str) and sku:
            ood_skus.add(sku)
        for v in info.get("vendors") or []:
            ood_vendors.add(str(v))

        fam = row.get("ood_family") or info.get("ood_family")
        if fam:
            ood_ho_family_counts[str(fam)] += 1
        for rid in info.get("expected_rule_ids") or []:
            if rid not in OOD_HOLDOUT_RULE_IDS:
                report.errors.append(
                    f"rl_ood_heldout_only[{idx}] ({row.get('scenario_id')}): non-heldout Axis 2/3 rule "
                    f"{rid!r} triggered in ood_heldout_only split"
                )
            else:
                ood_ho_rule_counts[str(rid)] += 1

    # 4. Cross-split disjointness checks
    all_ood_seeds = ood_seeds | ood_ho_seeds
    seed_overlap = train_val_seeds & all_ood_seeds
    if seed_overlap:
        report.errors.append(f"Seed overlap between train/val and ood splits: {sorted(seed_overlap)[:10]}")

    ood_cross_overlap = ood_seeds & ood_ho_seeds
    if ood_cross_overlap:
        report.errors.append(f"Seed overlap between ood_test and ood_heldout_only: {sorted(ood_cross_overlap)[:10]}")

    sku_overlap = train_val_skus & ood_skus
    if sku_overlap:
        report.errors.append(f"SKU overlap between train/val and ood_test: {sorted(sku_overlap)[:10]}")

    vendor_overlap = train_val_vendors & ood_vendors
    if vendor_overlap:
        report.errors.append(f"Vendor overlap between train/val and ood_test: {sorted(vendor_overlap)}")

    bad_tv_vendors = train_val_vendors & ood_vendor_set
    if bad_tv_vendors:
        report.errors.append(f"OOD_TEST_VENDORS leaked into train/val: {sorted(bad_tv_vendors)}")

    bad_ood_vendors = ood_vendors & tv_vendor_set
    if bad_ood_vendors:
        report.errors.append(f"TRAIN_VAL_VENDORS leaked into ood_test: {sorted(bad_ood_vendors)}")

    for fam in ALL_OOD_FAMILIES:
        if ood_family_counts[fam] == 0:
            report.errors.append(f"ood_test missing holdout family coverage: {fam}")
        if ood_ho_family_counts[fam] == 0:
            report.errors.append(f"ood_heldout_only missing holdout family coverage: {fam}")

    for rid in ("EU_ANNEX_V_12A", "EU_ANNEX_VI_4", "US_FDA_M020_COMBO", "EU_ANNEX_III_KOJIC_ACID"):
        if ood_rule_counts[rid] == 0:
            report.errors.append(f"ood_test missing active violation coverage for holdout rule: {rid}")
        if ood_ho_rule_counts[rid] == 0:
            report.errors.append(f"ood_heldout_only missing active violation coverage for holdout rule: {rid}")

    report.train_seed_count = len(train_seeds)
    report.val_seed_count = len(val_seeds)
    report.ood_seed_count = len(ood_seeds)
    report.ood_heldout_only_seed_count = len(ood_ho_seeds)
    report.ood_rule_counts = dict(sorted(ood_rule_counts.items()))
    report.ood_family_counts = dict(sorted(ood_family_counts.items()))
    report.ood_heldout_only_family_counts = dict(sorted(ood_ho_family_counts.items()))
    report.passed = len(report.errors) == 0
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Stage 3 SFT and RL datasets for zero cross-split leakage and strict SFT causality."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data_rl/stage3"),
        help="Directory containing exported Stage 3 datasets (default: data_rl/stage3)",
    )
    args = parser.parse_args(argv)
    report = audit_stage3_directory(args.data_dir)
    if not report.passed:
        print(f"FAIL: Stage 3 leakage/causality audit found {len(report.errors)} issue(s):", file=sys.stderr)
        for err in report.errors[:25]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"OK: Stage 3 leakage & causality audit passed with 0 findings "
        f"(train_seeds={report.train_seed_count}, val_seeds={report.val_seed_count}, "
        f"ood_seeds={report.ood_seed_count}, ood_heldout_only_seeds={report.ood_heldout_only_seed_count}, "
        f"sft_causal_verified={report.sft_causality_checked}/{report.sft_trajectory_count})."
    )
    print(f"    OOD holdout family coverage:      {report.ood_family_counts}")
    print(f"    OOD heldout-only family coverage: {report.ood_heldout_only_family_counts}")
    print(f"    OOD holdout rule triggers:        {report.ood_rule_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
