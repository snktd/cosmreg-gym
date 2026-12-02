"""Disjoint seed partitions, structural OOD holdout isolation, and balanced sampling schedules."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from cosmreg.canonical import canonicalize_target
from cosmreg.generator.config import ArchetypeName, SplitName
from cosmreg.schemas import FormulaEntry, Scenario, Verdict

# Disjoint seed intervals enforcing strict train / val / ood_test / ood_heldout_only separation
SPLIT_SEED_RANGES: dict[SplitName, tuple[int, int]] = {
    "train": (0, 99_999),
    "val": (100_000, 109_999),
    "ood_test": (200_000, 209_999),
    "ood_heldout_only": (300_000, 309_999),
}

# Structural OOD holdout rule families isolated EXCLUSIVELY to ood_test / ood_heldout_only
OOD_HOLDOUT_RULE_IDS: frozenset[str] = frozenset(
    {
        "EU_ANNEX_V_12A",
        "EU_ANNEX_VI_4",
        "EU_ANNEX_VI_4_LABEL",
        "US_FDA_M020_COMBO",
        "EU_ANNEX_III_KOJIC_ACID",
    }
)

# Canonical active ingredients belonging to the 4 OOD holdout families.
# Must appear in NEITHER expected_violations NOR resolved_state.formula in train/val.
OOD_HOLDOUT_CANONICAL_INGREDIENTS: frozenset[str] = frozenset(
    {
        "PROPYLPARABEN",
        "BUTYLPARABEN",
        "BENZOPHENONE-3",
        "AVOBENZONE",
        "KOJIC ACID",
    }
)

OodFamilyName = Literal[
    "ood_paraben_acid_eq",
    "ood_bp3_spray_label",
    "ood_m020_sunscreen_combo",
    "ood_kojic_acid_transition",
]

ALL_OOD_FAMILIES: tuple[OodFamilyName, ...] = (
    "ood_paraben_acid_eq",
    "ood_bp3_spray_label",
    "ood_m020_sunscreen_combo",
    "ood_kojic_acid_transition",
)


@dataclass(frozen=True)
class EpisodePlan:
    seed: int
    split: SplitName
    archetype: ArchetypeName
    target_verdict: Verdict
    ood_family: OodFamilyName | None = None
    sub_variant: str = "default"


def _collect_formula_canonical_incis(formula: list[FormulaEntry]) -> set[str]:
    """Recursively collect every canonical INCI referenced in a scenario's ResolvedProductState."""
    incis: set[str] = set()

    def _walk_components(comps: list) -> None:
        for comp in comps:
            incis.add(canonicalize_target(comp.inci))
            if comp.sub_components:
                _walk_components(comp.sub_components)

    for entry in formula:
        incis.add(canonicalize_target(entry.inci))
        if entry.blend_components:
            _walk_components(entry.blend_components)
    return incis


def check_ood_leakage(scenario: Scenario) -> list[str]:
    """Return any OOD holdout rule IDs or holdout formula ingredients present in a scenario."""
    leaks: list[str] = []
    for rid in scenario.expected_summary.expected_rule_ids:
        if rid in OOD_HOLDOUT_RULE_IDS:
            leaks.append(f"rule:{rid}")
    formula_incis = _collect_formula_canonical_incis(scenario.resolved_state.formula)
    for held in sorted(OOD_HOLDOUT_CANONICAL_INGREDIENTS):
        if held in formula_incis:
            leaks.append(f"ingredient:{held}")
    return leaks


class SplitManager:
    """Enforces disjoint seed partitions, structural OOD isolation, and class-ratio balance."""

    @staticmethod
    def validate_seed(split: SplitName, seed: int) -> None:
        if split not in SPLIT_SEED_RANGES:
            raise ValueError(
                f"Unknown split: {split!r}. Expected one of {sorted(SPLIT_SEED_RANGES)}."
            )
        lo, hi = SPLIT_SEED_RANGES[split]
        if not (lo <= seed <= hi):
            raise ValueError(
                f"Seed {seed} is outside the disjoint range [{lo}, {hi}] for split {split!r}."
            )

    @staticmethod
    def resolve_seed(split: SplitName, index: int) -> int:
        if index < 0:
            raise ValueError(f"Episode index must be non-negative, got {index}")
        lo, hi = SPLIT_SEED_RANGES[split]
        seed = lo + index
        if seed > hi:
            raise ValueError(f"Index {index} overflows split {split!r} upper bound {hi}")
        return seed

    @staticmethod
    def infer_split_from_seed(seed: int) -> SplitName:
        for split_name, (lo, hi) in SPLIT_SEED_RANGES.items():
            if lo <= seed <= hi:
                return split_name
        raise ValueError(f"Seed {seed} does not belong to any configured split partition.")

    @classmethod
    def plan_episode(cls, split: SplitName, seed: int) -> EpisodePlan:
        """Deterministically pick archetype, target verdict, and sub-variant for (split, seed).

        - ``train`` / ``val``: balanced ~55% NON_COMPLIANT, ~25% COMPLIANT, ~20% INSUFFICIENT_EVIDENCE
          across all 6 archetypes while strictly excluding the 4 OOD holdout families.
        - ``ood_test`` / ``ood_heldout_only``: cycles evenly across all 4 OOD holdout families with
          BOTH violations (~50%) and compliant decoys (~50%) so models cannot game OOD splits by
          flagging unfamiliar actives. ``ood_heldout_only`` additionally holds Axis 2 (EU allergens)
          and Axis 3 (US MoCRA/claims) strictly compliant so ONLY the 4 held-out OOD statutes vary.
        """
        cls.validate_seed(split, seed)
        rng = random.Random(seed ^ 0x5A17C0DE)

        if split in ("ood_test", "ood_heldout_only"):
            offset = seed - SPLIT_SEED_RANGES[split][0]
            # 8-slot deterministic cycle: every OOD family gets both NON_COMPLIANT and COMPLIANT
            # cleanly within every block of 8 seeds (50% violation / 50% compliant decoy).
            family = ALL_OOD_FAMILIES[offset % len(ALL_OOD_FAMILIES)]
            is_violation = ((offset // len(ALL_OOD_FAMILIES)) % 2) == 0
            target_verdict = Verdict.NON_COMPLIANT if is_violation else Verdict.COMPLIANT
            archetype_map: dict[OodFamilyName, ArchetypeName] = {
                "ood_paraben_acid_eq": "multi_source_blend_rollup",
                "ood_bp3_spray_label": "secondary_condition_dual_market",
                "ood_m020_sunscreen_combo": "secondary_condition_dual_market",
                "ood_kojic_acid_transition": "transition_date_market_action",
            }
            sub_variant = "violation" if is_violation else "compliant_decoy"
            return EpisodePlan(
                seed=seed,
                split=split,
                archetype=archetype_map[family],
                target_verdict=target_verdict,
                ood_family=family,
                sub_variant=sub_variant,
            )

        # Stratified 20-slot permutation for train & val guarantees exact ~55% / ~25% / ~20% balance
        # over every window of 20 seeds while staying randomized per block via isolated RNG.
        lo = SPLIT_SEED_RANGES[split][0]
        offset = seed - lo
        block_id = offset // 20
        slot_in_block = offset % 20

        # 11 NON_COMPLIANT (55%), 5 COMPLIANT (25%), 4 INSUFFICIENT_EVIDENCE (20%)
        block_schedule: list[tuple[ArchetypeName, Verdict, str]] = [
            # 11 NON_COMPLIANT across all math, revision, transition, and secondary-condition paths
            ("multi_source_blend_rollup", Verdict.NON_COMPLIANT, "batch_mass_assay_phenoxyethanol"),
            ("multi_source_blend_rollup", Verdict.NON_COMPLIANT, "nested_3level_blend_salicylic"),
            ("multi_source_blend_rollup", Verdict.NON_COMPLIANT, "volumetric_sg_benzoate"),
            ("multi_source_blend_rollup", Verdict.NON_COMPLIANT, "fragrance_allergen_leave_on"),
            ("multi_source_blend_rollup", Verdict.NON_COMPLIANT, "fragrance_allergen_rinse_off"),
            ("multi_source_blend_rollup", Verdict.NON_COMPLIANT, "vitamin_a_retinol_equiv"),
            ("cross_lot_revision_capa", Verdict.NON_COMPLIANT, "capa_lot_upgrade_breach"),
            ("transition_date_market_action", Verdict.NON_COMPLIANT, "post_cutoff_breach"),
            ("secondary_condition_dual_market", Verdict.NON_COMPLIANT, "dual_acne_combo_and_claims"),
            ("secondary_condition_dual_market", Verdict.NON_COMPLIANT, "drug_claim_or_age_ban"),
            ("secondary_condition_dual_market", Verdict.NON_COMPLIANT, "mocra_and_lead_impurity"),
            # 5 COMPLIANT decoys (safe 85-94% cap buffers & buried CAPA packets)
            ("buried_evidence_compliant_decoy", Verdict.COMPLIANT, "buried_capa_allergen_safe"),
            ("multi_source_blend_rollup", Verdict.COMPLIANT, "batch_mass_assay_phenoxyethanol"),
            ("multi_source_blend_rollup", Verdict.COMPLIANT, "fragrance_allergen_safe_decoy"),
            ("cross_lot_revision_capa", Verdict.COMPLIANT, "capa_remediated_compliant"),
            ("transition_date_market_action", Verdict.COMPLIANT, "pre_cutoff_sell_through"),
            # 4 INSUFFICIENT_EVIDENCE (lot-ID vigilance traps across distinct blocker types)
            ("lot_id_abstention_trap", Verdict.INSUFFICIENT_EVIDENCE, "missing_supplier_coa"),
            ("lot_id_abstention_trap", Verdict.INSUFFICIENT_EVIDENCE, "missing_allergen_cert"),
            ("lot_id_abstention_trap", Verdict.INSUFFICIENT_EVIDENCE, "missing_heavy_metal_assay"),
            ("lot_id_abstention_trap", Verdict.INSUFFICIENT_EVIDENCE, "missing_hcho_stability"),
        ]
        block_rng = random.Random((block_id + 1) * 1_000_003 ^ (0xA11CE if split == "train" else 0xB0B))
        block_rng.shuffle(block_schedule)
        archetype, verdict, sub_variant = block_schedule[slot_in_block]
        # Consume rng deterministically just to validate isolation
        _ = rng.random()

        return EpisodePlan(
            seed=seed,
            split=split,
            archetype=archetype,
            target_verdict=verdict,
            ood_family=None,
            sub_variant=sub_variant,
        )
