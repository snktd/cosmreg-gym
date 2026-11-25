"""Gate 3 RLVR, causal SFT export, and Prime Intellect verifiers integration layer."""

from cosmreg.rl.export import (
    CollectedTrajectory,
    SFTFormat,
    collect_oracle_trajectory,
    export_rl_dataset_jsonl,
    export_sft_jsonl,
    format_trajectory_for_sft,
    verify_trajectory_causality,
)
from cosmreg.rl.verifiers_adapter import (
    CosmRegTaskset,
    CosmRegVerifiersRubric,
    EpisodeRolloutState,
    build_verifiers_env,
)

__all__ = [
    "CollectedTrajectory",
    "CosmRegTaskset",
    "CosmRegVerifiersRubric",
    "EpisodeRolloutState",
    "SFTFormat",
    "build_verifiers_env",
    "collect_oracle_trajectory",
    "export_rl_dataset_jsonl",
    "export_sft_jsonl",
    "format_trajectory_for_sft",
    "verify_trajectory_causality",
]
