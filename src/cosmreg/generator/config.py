"""Difficulty presets and configuration types for Gate 3 procedural scenario generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GeneratorDifficulty = Literal["small_rl", "lot_indexed_hard", "frontier_stress", "messy_compound"]
SplitName = Literal["train", "val", "ood_test", "ood_heldout_only"]
ArchetypeName = Literal[
    "multi_source_blend_rollup",
    "cross_lot_revision_capa",
    "transition_date_market_action",
    "secondary_condition_dual_market",
    "lot_id_abstention_trap",
    "buried_evidence_compliant_decoy",
]

ALL_DIFFICULTIES: tuple[GeneratorDifficulty, ...] = (
    "small_rl",
    "lot_indexed_hard",
    "frontier_stress",
    "messy_compound",
)
ALL_SPLITS: tuple[SplitName, ...] = ("train", "val", "ood_test", "ood_heldout_only")
ALL_ARCHETYPES: tuple[ArchetypeName, ...] = (
    "multi_source_blend_rollup",
    "cross_lot_revision_capa",
    "transition_date_market_action",
    "secondary_condition_dual_market",
    "lot_id_abstention_trap",
    "buried_evidence_compliant_decoy",
)

# Boundary buffers so floating-point conversions never collide with the verifier's 2% tolerance.
COMPLIANT_CAP_RATIO_RANGE: tuple[float, float] = (0.85, 0.94)
VIOLATION_CAP_RATIO_RANGE: tuple[float, float] = (1.08, 1.32)


@dataclass(frozen=True)
class DifficultyPreset:
    name: GeneratorDifficulty
    tier: Literal[4, 5]
    bom_ingredient_range: tuple[int, int]
    min_qms_files: int
    max_qms_files: int
    base_distractor_pack: Literal["none", "gate2", "gate2_5_lot_indexed"]
    extra_procedural_distractors: tuple[int, int]
    enable_text_search: bool
    lot_indexed_raw_docs: bool
    max_turns: int
    max_tool_calls: int
    optimal_turns_range: tuple[int, int]


DIFFICULTY_PRESETS: dict[GeneratorDifficulty, DifficultyPreset] = {
    "small_rl": DifficultyPreset(
        name="small_rl",
        tier=4,
        bom_ingredient_range=(4, 7),
        min_qms_files=16,
        max_qms_files=28,
        base_distractor_pack="none",
        extra_procedural_distractors=(16, 22),
        # Unified 6-tool action space across all Gate 3 curriculum presets
        enable_text_search=True,
        lot_indexed_raw_docs=False,
        max_turns=18,
        max_tool_calls=30,
        optimal_turns_range=(6, 8),
    ),
    "lot_indexed_hard": DifficultyPreset(
        name="lot_indexed_hard",
        tier=5,
        bom_ingredient_range=(12, 18),
        min_qms_files=60,
        max_qms_files=80,
        base_distractor_pack="none",
        extra_procedural_distractors=(60, 72),
        enable_text_search=True,
        lot_indexed_raw_docs=True,
        max_turns=22,
        max_tool_calls=45,
        optimal_turns_range=(8, 11),
    ),
    "frontier_stress": DifficultyPreset(
        name="frontier_stress",
        tier=5,
        bom_ingredient_range=(18, 24),
        min_qms_files=70,
        max_qms_files=98,
        base_distractor_pack="none",
        extra_procedural_distractors=(72, 86),
        enable_text_search=True,
        lot_indexed_raw_docs=True,
        max_turns=24,
        # Tight retrieval discipline for frontier stress testing
        max_tool_calls=40,
        optimal_turns_range=(9, 13),
    ),
    "messy_compound": DifficultyPreset(
        name="messy_compound",
        tier=5,
        bom_ingredient_range=(18, 24),
        min_qms_files=75,
        max_qms_files=105,
        base_distractor_pack="none",
        extra_procedural_distractors=(66, 78),
        enable_text_search=True,
        lot_indexed_raw_docs=True,
        max_turns=28,
        max_tool_calls=55,
        optimal_turns_range=(10, 15),
    ),
}


def get_difficulty_preset(difficulty: str) -> DifficultyPreset:
    """Resolve a difficulty string to its immutable DifficultyPreset."""
    if difficulty not in DIFFICULTY_PRESETS:
        raise ValueError(
            f"Unknown Gate 3 difficulty: {difficulty!r}. "
            f"Expected one of {sorted(DIFFICULTY_PRESETS)}."
        )
    return DIFFICULTY_PRESETS[difficulty]  # type: ignore[index]
