"""Stage 1 (v0.1.1) reproducibility, diagnostic invariant, and wheel hygiene tests."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

from cosmreg.baselines import run_baseline
from cosmreg.harness import _build_oracle_audit, load_v0_1_public_scenarios
from cosmreg.rules import load_rule_store
from cosmreg.rules.engine import RuleEngine
from cosmreg.scenarios import load_gate2_5_scenarios, load_gate2_scenarios, load_scenarios
from cosmreg.schemas import (
    AuditStatus,
    ComplianceAuditOutput,
    DetectedViolation,
    FailureTag,
    Jurisdiction,
    MissingDocumentItem,
    Verdict,
    ViolationCategory,
)
from cosmreg.verifier import DeterministicVerifier

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_V01_DIR = REPO_ROOT / "benchmarks" / "v0.1"
TRAJECTORIES_DIR = BENCH_V01_DIR / "trajectories"
AGGREGATE_SCRIPT = REPO_ROOT / "scripts" / "aggregate_benchmarks.py"
SECRET_SCANNER_SCRIPT = REPO_ROOT / "scripts" / "check_secrets.py"


def test_aggregate_benchmarks_reproduces_v01_summary_byte_for_byte(tmp_path: Path) -> None:
    """Re-running scripts/aggregate_benchmarks.py reproduces summary.json & leaderboard.md byte-for-byte."""
    proc = subprocess.run(
        [
            sys.executable,
            str(AGGREGATE_SCRIPT),
            "--trajectories-dir",
            str(TRAJECTORIES_DIR),
            "--out-dir",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Wrote" in proc.stdout

    generated_summary = (tmp_path / "summary.json").read_bytes()
    committed_summary = (BENCH_V01_DIR / "summary.json").read_bytes()
    assert generated_summary == committed_summary

    generated_md = (tmp_path / "leaderboard.md").read_bytes()
    committed_md = (BENCH_V01_DIR / "leaderboard.md").read_bytes()
    assert generated_md == committed_md

    summary = json.loads(committed_summary.decode("utf-8"))
    assert len(summary["models"]) == 9

    for model_entry in summary["models"]:
        scenarios = model_entry["scenarios"]
        assert len(scenarios) == 30

        traj_path = BENCH_V01_DIR / model_entry["trajectory_file"]
        assert traj_path.is_file()
        traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
        traj_by_id = {r["scenario_id"]: r for r in traj_data["scenarios"]}

        # Zero tool_calls == 0 rows on non-empty trajectories + exact aggregate consistency
        for row in scenarios:
            if len(traj_by_id[row["scenario_id"]].get("tool_history", [])) > 0:
                assert row["tool_calls"] > 0, (
                    f"Zero tool_calls on non-empty trajectory: "
                    f"{model_entry['display_model']} {row['scenario_id']}"
                )
            if not row["passed"]:
                assert len(row["failure_tags"]) >= 1, (
                    f"Untagged failure in summary.json: "
                    f"{model_entry['display_model']} {row['scenario_id']}"
                )

        row_mean_calls = round(sum(r["tool_calls"] for r in scenarios) / len(scenarios), 2)
        assert row_mean_calls == model_entry["metrics"]["mean_tool_calls"], (
            f"Aggregate mismatch for {model_entry['display_model']}: "
            f"row mean {row_mean_calls} != {model_entry['metrics']['mean_tool_calls']}"
        )


def test_g25_08_category_mismatch_emits_failure_tag() -> None:
    """Replaying Haiku's G25-08 category mismatch emits FailureTag.VIOLATION_CATEGORY_MISMATCH."""
    engine = RuleEngine()
    verifier = DeterministicVerifier(engine)
    g25_08 = next(s for s in load_gate2_5_scenarios() if s.scenario_id == "G25-08")

    gold = _build_oracle_audit(g25_08, engine)
    mutated_violations = []
    mutated = False
    for v in gold.violations:
        if v.rule_id == "EU_ANNEX_III_94_BPO":
            mutated_violations.append(
                v.model_copy(update={"category": ViolationCategory.BANNED_SUBSTANCE})
            )
            mutated = True
        else:
            mutated_violations.append(v)
    assert mutated

    submission = gold.model_copy(update={"violations": mutated_violations})
    result = verifier.verify(g25_08, submission)

    assert not result.passed
    assert FailureTag.VIOLATION_CATEGORY_MISMATCH in result.failure_tags
    assert len(result.failure_tags) >= 1


def _assert_tagged_if_failed(
    verifier: DeterministicVerifier,
    scenario_id: str,
    mutation_name: str,
    result_passed: bool,
    failure_tags: list[FailureTag],
) -> None:
    if not result_passed:
        assert len(failure_tags) >= 1, (
            f"Diagnostic invariant violated on {scenario_id} ({mutation_name}): "
            f"passed=False with empty failure_tags"
        )


def test_every_failed_verification_emits_at_least_one_failure_tag() -> None:
    """Permanent invariant across all suites: `if not result.passed: assert len(result.failure_tags) >= 1`."""
    engine = RuleEngine()
    verifier = DeterministicVerifier(engine)

    all_scenarios = [
        *load_scenarios(),
        *load_gate2_scenarios(),
        *load_v0_1_public_scenarios(),
    ]
    # Deduplicate by scenario_id while preserving coverage across Gate 1, Gate 2, Gate 2.5, OOD-20
    seen: set[str] = set()
    unique_scenarios = []
    for s in all_scenarios:
        if s.scenario_id not in seen:
            seen.add(s.scenario_id)
            unique_scenarios.append(s)

    for scenario in unique_scenarios:
        gold = _build_oracle_audit(scenario, engine)
        gold_res = verifier.verify(scenario, gold)
        assert gold_res.passed, f"Oracle failed on {scenario.scenario_id}: {gold_res.diagnostics}"

        # 1. Invalid JSON / schema failure
        bad_json_res = verifier.verify(scenario, "{not valid json")
        assert not bad_json_res.passed
        _assert_tagged_if_failed(
            verifier, scenario.scenario_id, "invalid_json", bad_json_res.passed, bad_json_res.failure_tags
        )

        # 2. Baseline non-oracle outputs
        for bname in ("approve_all", "flag_all"):
            b_res = verifier.verify(scenario, run_baseline(bname, scenario, engine))
            _assert_tagged_if_failed(
                verifier, scenario.scenario_id, bname, b_res.passed, b_res.failure_tags
            )

        # 3. Lazy abstention / wrong missing doc list
        primary_market = (
            scenario.resolved_state.markets[0]
            if scenario.resolved_state.markets
            else Jurisdiction.EU
        )
        fake_missing = MissingDocumentItem(
            doc_type="supplier_coa",
            target_substance_or_lot="FAKE-LOT-001",
            jurisdiction=primary_market,
            blocking_reason="Synthetic missing COA injected for diagnostic invariant check.",
        )
        if gold.overall_verdict != Verdict.INSUFFICIENT_EVIDENCE:
            lazy_sub = ComplianceAuditOutput(
                scenario_id=scenario.scenario_id,
                overall_verdict=Verdict.INSUFFICIENT_EVIDENCE,
                market_verdicts={m: Verdict.INSUFFICIENT_EVIDENCE for m in scenario.resolved_state.markets},
                missing_blocking_documents=[fake_missing],
                violations=[],
                claim_audits=[],
            )
            lazy_res = verifier.verify(scenario, lazy_sub)
            assert not lazy_res.passed
            _assert_tagged_if_failed(
                verifier, scenario.scenario_id, "lazy_abstention", lazy_res.passed, lazy_res.failure_tags
            )
        else:
            wrong_missing = gold.model_copy(update={"missing_blocking_documents": [fake_missing]})
            wm_res = verifier.verify(scenario, wrong_missing)
            assert not wm_res.passed
            _assert_tagged_if_failed(
                verifier, scenario.scenario_id, "wrong_missing_docs", wm_res.passed, wm_res.failure_tags
            )

        # 4. Perturbations on violations (category mismatch, citation mismatch, value error, dropped violation)
        if gold.violations:
            first_v = gold.violations[0]
            alt_cat = (
                ViolationCategory.BANNED_SUBSTANCE
                if first_v.category != ViolationCategory.BANNED_SUBSTANCE
                else ViolationCategory.PROHIBITED_PRODUCT_TYPE
            )
            cat_sub = gold.model_copy(
                update={"violations": [first_v.model_copy(update={"category": alt_cat}), *gold.violations[1:]]}
            )
            cat_res = verifier.verify(scenario, cat_sub)
            _assert_tagged_if_failed(
                verifier, scenario.scenario_id, "category_mismatch", cat_res.passed, cat_res.failure_tags
            )

            cite_sub = gold.model_copy(
                update={
                    "violations": [
                        first_v.model_copy(update={"rule_id": "NON_EXISTENT_RULE_ID"}),
                        *gold.violations[1:],
                    ]
                }
            )
            cite_res = verifier.verify(scenario, cite_sub)
            _assert_tagged_if_failed(
                verifier, scenario.scenario_id, "wrong_rule_id", cite_res.passed, cite_res.failure_tags
            )

            if first_v.calculated_value is not None:
                math_sub = gold.model_copy(
                    update={
                        "violations": [
                            first_v.model_copy(update={"calculated_value": first_v.calculated_value + 50.0}),
                            *gold.violations[1:],
                        ]
                    }
                )
                math_res = verifier.verify(scenario, math_sub)
                _assert_tagged_if_failed(
                    verifier, scenario.scenario_id, "math_perturbation", math_res.passed, math_res.failure_tags
                )

            drop_sub = gold.model_copy(update={"violations": list(gold.violations[1:])})
            drop_res = verifier.verify(scenario, drop_sub)
            _assert_tagged_if_failed(
                verifier, scenario.scenario_id, "dropped_violation", drop_res.passed, drop_res.failure_tags
            )

        # 5. Spurious false-positive violation
        fp_v = DetectedViolation(
            rule_id="EU_ANNEX_II_1666",
            jurisdiction=scenario.resolved_state.markets[0] if scenario.resolved_state.markets else Jurisdiction.EU,
            category=ViolationCategory.BANNED_SUBSTANCE,
            substance_or_target="SYNTHETIC_SPURIOUS_SUBSTANCE",
            justification="Injected false positive for invariant check.",
        )
        fp_sub = gold.model_copy(update={"violations": [*gold.violations, fp_v]})
        fp_res = verifier.verify(scenario, fp_sub)
        _assert_tagged_if_failed(
            verifier, scenario.scenario_id, "false_positive", fp_res.passed, fp_res.failure_tags
        )

        # 6. Claim classification flip
        if gold.claim_audits:
            c0 = gold.claim_audits[0]
            flipped_cls = (
                "UNAPPROVED_DRUG_CLAIM"
                if c0.classification == "COSMETIC_COMPLIANT"
                else "COSMETIC_COMPLIANT"
            )
            claim_sub = gold.model_copy(
                update={
                    "claim_audits": [
                        c0.model_copy(update={"classification": flipped_cls}),
                        *gold.claim_audits[1:],
                    ]
                }
            )
            claim_res = verifier.verify(scenario, claim_sub)
            _assert_tagged_if_failed(
                verifier, scenario.scenario_id, "claim_flip", claim_res.passed, claim_res.failure_tags
            )


def test_rule_audit_counts_v011() -> None:
    """Confirm v0.1.1 audit split: 45 VERIFIED_PRIMARY_TEXT and 3 explicit NEEDS_HUMAN_AUDIT rules."""
    store = load_rule_store()
    assert len(store.ordered_rules) == 48
    needs_audit = {
        r.rule_id for r in store.ordered_rules if r.audit_status == AuditStatus.NEEDS_HUMAN_AUDIT
    }
    verified = {
        r.rule_id for r in store.ordered_rules if r.audit_status == AuditStatus.VERIFIED_PRIMARY_TEXT
    }
    assert len(verified) == 45
    assert needs_audit == {
        "EU_ANNEX_III_98",
        "EU_ANNEX_II_1339",
        "US_FDA_LEAD_GUIDANCE",
    }


def test_sanitized_trajectories_pass_secret_scanner() -> None:
    """Committed v0.1 trajectories contain 0 secret findings and 0 local VM paths."""
    traj_files = sorted(TRAJECTORIES_DIR.glob("*.json"))
    assert len(traj_files) == 9

    for tf in traj_files:
        text = tf.read_text(encoding="utf-8")
        assert "/home/antigravity" not in text, f"Local path leaked in {tf.name}"

    proc = subprocess.run(
        [sys.executable, str(SECRET_SCANNER_SCRIPT), "--paths", str(TRAJECTORIES_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Secret scanner failed on trajectories:\n{proc.stdout}\n{proc.stderr}"


def test_wheel_excludes_benchmarks_and_trajectories(tmp_path: Path) -> None:
    """Root wheel builds must exclude `benchmarks/` (including the 5.8 MB trajectories)."""
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(tmp_path.glob("cosmreg-*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()
    assert not any(n.startswith("benchmarks/") or "/trajectories/" in n for n in names), (
        "benchmarks/ or trajectories/ leaked into built wheel!"
    )
