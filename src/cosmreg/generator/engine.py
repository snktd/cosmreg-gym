"""Deterministic seeded procedural ScenarioGenerator with built-in self-validation."""

from __future__ import annotations

import random

from cosmreg.generator.archetypes import synthesize_archetype_draft
from cosmreg.generator.compound import synthesize_compound_draft
from cosmreg.generator.config import (
    GeneratorDifficulty,
    SplitName,
    get_difficulty_preset,
)
from cosmreg.generator.splits import EpisodePlan, SplitManager, check_ood_leakage
from cosmreg.generator.templates import build_procedural_distractors
from cosmreg.rules.engine import RuleEngine
from cosmreg.sandbox.workspace import QMSWorkspace
from cosmreg.schemas import ExpectedSummary, Scenario


class CosmRegScenarioGenerator:
    """Gate 3 seeded procedural scenario synthesizer implementing ``ScenarioGenerator``.

    Uses an isolated ``random.Random(seed)`` instance per episode and runs
    ``RuleEngine.evaluate()`` forward synthesis + self-validation on every generated
    ``Scenario`` to guarantee zero label/document drift and zero OOD leakage.
    """

    def __init__(
        self,
        *,
        rule_engine: RuleEngine | None = None,
        default_difficulty: GeneratorDifficulty = "small_rl",
        default_split: SplitName = "train",
        validate_on_generate: bool = True,
    ) -> None:
        self.rule_engine = rule_engine or RuleEngine()
        self.default_difficulty: GeneratorDifficulty = default_difficulty
        self.default_split: SplitName = default_split
        self.validate_on_generate = validate_on_generate

    def generate_with_plan(
        self,
        seed: int,
        *,
        difficulty: str | None = None,
        split: str | None = None,
    ) -> tuple[Scenario, EpisodePlan]:
        """Synthesize and self-validate a ``(Scenario, EpisodePlan)`` pair for ``(seed, split, difficulty)``."""
        eff_diff = difficulty or self.default_difficulty
        preset = get_difficulty_preset(eff_diff)
        eff_split: SplitName = (split or self.default_split)  # type: ignore[assignment]

        plan = SplitManager.plan_episode(eff_split, seed)
        # Isolated per-episode RNG using a fixed preset salt (process-deterministic across PYTHONHASHSEED)
        preset_salt = {
            "small_rl": 0x1111_2222,
            "lot_indexed_hard": 0x3333_4444,
            "frontier_stress": 0x5555_6666,
            "messy_compound": 0x7777_8888,
        }[preset.name]
        rng = random.Random(((seed + 1) * 2_654_435_761) ^ preset_salt)

        from cosmreg.generator.templates import QmsNamingFactory

        naming = QmsNamingFactory(rng=rng, split=eff_split)
        draft = (
            synthesize_compound_draft(naming, plan, preset)
            if preset.name == "messy_compound"
            else synthesize_archetype_draft(naming, plan, preset)
        )
        proc_distractors, dist_catalog = build_procedural_distractors(
            naming,
            preset=preset,
            forbidden_tokens=draft.text_integrity_checks.forbidden_anywhere_in_qms,
        )
        all_docs = [*draft.documents, *proc_distractors]
        all_catalog = [*draft.supplier_catalog, *dist_catalog]

        # Authoritative forward evaluation via RuleEngine (zero drift)
        gt = self.rule_engine.evaluate(draft.resolved_state)
        expected_summary = ExpectedSummary(
            overall_verdict=gt.overall_verdict,
            market_verdicts=dict(gt.market_verdicts),
            expected_rule_ids=sorted({v.rule_id for v in gt.violations}),
            expected_violation_count=len(gt.violations),
            expected_missing_doc_count=len(gt.expected_missing_documents),
        )

        scenario = Scenario(
            scenario_id=draft.scenario_id,
            tier=preset.tier,
            title=draft.title,
            group=draft.group,  # type: ignore[arg-type]
            sku=draft.sku,
            is_compliant_decoy=draft.is_compliant_decoy,
            is_gate2_sandbox=True,
            optimal_turns=draft.optimal_turns,
            product_brief=draft.product_brief,
            targets_to_resolve=draft.targets_to_resolve,
            obsolete_revision_values=draft.obsolete_revision_values,
            documents=all_docs,
            supplier_catalog=all_catalog,
            include_distractor_pack=preset.base_distractor_pack != "none",
            distractor_pack=preset.base_distractor_pack,
            resolved_state=draft.resolved_state,
            expected_summary=expected_summary,
            text_integrity_checks=draft.text_integrity_checks,
        )

        if self.validate_on_generate:
            self._self_validate(scenario, plan, preset)

        return scenario, plan

    def generate(
        self,
        seed: int,
        tier: int = 2,
        *,
        difficulty: str | None = None,
        split: str = "train",
    ) -> Scenario:
        """Implement ``ScenarioGenerator.generate`` protocol."""
        _ = tier  # Tier is governed by the selected Gate 3 difficulty preset
        eff_split = split if split != "train" or self.default_split == "train" else self.default_split
        # If caller explicitly passed default_split='ood_test' on generator and calls generate(seed),
        # respect self.default_split when seed belongs to it, otherwise use explicit split.
        try:
            SplitManager.validate_seed(eff_split, seed)
        except ValueError:
            eff_split = SplitManager.infer_split_from_seed(seed)
        scenario, _ = self.generate_with_plan(seed, difficulty=difficulty, split=eff_split)
        return scenario

    def _self_validate(
        self,
        scenario: Scenario,
        plan: EpisodePlan,
        preset,
    ) -> None:
        if scenario.expected_summary.overall_verdict != plan.target_verdict:
            raise AssertionError(
                f"Generator verdict invariant failed for seed={plan.seed} ({plan.archetype}/{plan.sub_variant}): "
                f"expected {plan.target_verdict}, got {scenario.expected_summary.overall_verdict}"
            )

        if plan.split in ("train", "val"):
            leaks = check_ood_leakage(scenario)
            if leaks:
                raise AssertionError(
                    f"OOD leakage detected in split={plan.split} seed={plan.seed}: {leaks}"
                )
        elif plan.split == "ood_heldout_only":
            from cosmreg.generator.splits import OOD_HOLDOUT_RULE_IDS

            non_ood_rules = [
                rid
                for rid in scenario.expected_summary.expected_rule_ids
                if rid not in OOD_HOLDOUT_RULE_IDS
            ]
            if non_ood_rules:
                raise AssertionError(
                    f"Non-heldout Axis 2/3 rule(s) triggered in ood_heldout_only seed={plan.seed}: "
                    f"{non_ood_rules}"
                )

        active_corpus = "\n".join(
            f"{d.title}\n{d.content}" for d in scenario.documents if d.status == "ACTIVE"
        )
        superseded_corpus = "\n".join(
            f"{d.title}\n{d.content}" for d in scenario.documents if d.status != "ACTIVE"
        )
        for tok in scenario.text_integrity_checks.required_in_active_docs:
            if tok not in active_corpus:
                raise AssertionError(
                    f"{scenario.scenario_id}: required active token {tok!r} missing"
                )
        for tok in scenario.text_integrity_checks.required_only_in_superseded_docs:
            if tok not in superseded_corpus:
                raise AssertionError(
                    f"{scenario.scenario_id}: superseded token {tok!r} missing"
                )
            if tok in active_corpus:
                raise AssertionError(
                    f"{scenario.scenario_id}: superseded token {tok!r} leaked into active docs"
                )

        ws = QMSWorkspace.from_scenario(scenario, self.rule_engine.store, difficulty="auto")
        n_files = len(ws.documents)
        if not (preset.min_qms_files <= n_files <= preset.max_qms_files):
            raise AssertionError(
                f"{scenario.scenario_id}: mounted QMS file count {n_files} outside "
                f"[{preset.min_qms_files}, {preset.max_qms_files}] for difficulty={preset.name}"
            )
        full_qms = "\n".join(f"{d.title}\n{d.content}" for d in ws.documents).lower()
        for forbidden in scenario.text_integrity_checks.forbidden_anywhere_in_qms:
            if forbidden.lower() in full_qms:
                raise AssertionError(
                    f"{scenario.scenario_id}: forbidden token {forbidden!r} leaked into QMS"
                )
