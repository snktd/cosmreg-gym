"""Gate 3 seeded procedural scenario generator & structural OOD split package."""

from cosmreg.generator.config import (
    ALL_ARCHETYPES,
    ALL_DIFFICULTIES,
    ALL_SPLITS,
    COMPLIANT_CAP_RATIO_RANGE,
    DIFFICULTY_PRESETS,
    VIOLATION_CAP_RATIO_RANGE,
    ArchetypeName,
    DifficultyPreset,
    GeneratorDifficulty,
    SplitName,
    get_difficulty_preset,
)
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.generator.splits import (
    ALL_OOD_FAMILIES,
    OOD_HOLDOUT_CANONICAL_INGREDIENTS,
    OOD_HOLDOUT_RULE_IDS,
    SPLIT_SEED_RANGES,
    EpisodePlan,
    OodFamilyName,
    SplitManager,
    check_ood_leakage,
)

__all__ = [
    "ALL_ARCHETYPES",
    "ALL_DIFFICULTIES",
    "ALL_OOD_FAMILIES",
    "ALL_SPLITS",
    "COMPLIANT_CAP_RATIO_RANGE",
    "DIFFICULTY_PRESETS",
    "OOD_HOLDOUT_CANONICAL_INGREDIENTS",
    "OOD_HOLDOUT_RULE_IDS",
    "SPLIT_SEED_RANGES",
    "VIOLATION_CAP_RATIO_RANGE",
    "ArchetypeName",
    "CosmRegScenarioGenerator",
    "DifficultyPreset",
    "EpisodePlan",
    "GeneratorDifficulty",
    "OodFamilyName",
    "SplitManager",
    "SplitName",
    "check_ood_leakage",
    "get_difficulty_preset",
]
