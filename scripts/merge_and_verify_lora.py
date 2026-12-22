#!/usr/bin/env python3
"""Merge a prime-rl LoRA checkpoint into standalone HF BF16 weights and verify exact adapter parity.

Runs BEFORE any vLLM eval spend:
1. Reads a `prime-rl` DCP LoRA checkpoint (`<run>/checkpoints/step_<N>` containing `trainer/mapping.json`
   and `trainer/.metadata`), computes the exact `prime-rl` LoRA merge
   `W_merged = (W_base.float() + scale * (lora_B.float() @ lora_A.float())).to(torch.bfloat16)`
   for every adapted tensor, and exports a standalone Hugging Face BF16 model directory (safetensors
   shards + `model.safetensors.index.json` + `config.json` + tokenizer/generation assets).
2. Verifies the merged standalone model reproduces BOTH the unmerged adapter AND `prime-rl`'s
   trainer-logged validation losses (`run_sft_validation` exact token-weighted mean cross-entropy,
   `prime_rl/trainer/train.py:374-426`) BEFORE exiting 0:
   - Base model held-out loss vs. trainer step-0 logged val loss (`--trainer-val-loss-step0`).
   - Standalone merged BF16 held-out loss vs. trainer checkpoint logged val loss (`--trainer-val-loss-ckpt`).
   - Standalone merged BF16 held-out loss vs. unmerged base+LoRA hooked loss (`--loss-tol`).
   - Greedy generation (`do_sample=False`, `max_new_tokens=256`) on 3 fixed `val/messy_compound`
     prompts (seeds `100000, 100001, 100002`): logs first divergent token index + top-5 logit delta
     as a diagnostic warning if loss parity passes but greedy diverges (still hard-fails on any
     loss parity failure).
3. Writes `<output_dir>/merge_parity_report.json` and exits non-zero if any loss parity check fails.

Usage (on RunPod GPU pod inside the prime-rl / torch venv):
    python scripts/merge_and_verify_lora.py \\
        --ckpt-dir /workspace/runs/stage3/cosmreg-v024-sft-qwen35-9b-lora/checkpoints/step_80 \\
        --base-model Qwen/Qwen3.5-9B \\
        --val-jsonl /root/cosmreg-gym/data_rl/stage3/sft_qwen35_reasoning/validation.jsonl \\
        --output-dir /workspace/merged/sft_step80_bf16 \\
        --trainer-val-loss-step0 0.5123 \\
        --trainer-val-loss-ckpt 0.2841 \\
        --require-trainer-val-loss
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

DEFAULT_GREEDY_SEEDS: tuple[int, ...] = (100000, 100001, 100002)
DEFAULT_MAX_SHARD_BYTES: int = 4 * 1024**3  # 4 GiB per safetensors shard
DEFAULT_LOSS_TOL: float = 5e-3  # Fallback absolute tol only when base_val_loss is absent or gain <= 0
DEFAULT_MAX_MERGE_PENALTY_RATIO: float = 0.10  # Relative gate: (merged - adapter) <= 10% of (base - adapter) gain
DEFAULT_TRAINER_LOSS_TOL: float = 1e-2

_SAFETENSORS_DTYPE_TO_TORCH_NAME: dict[str, str] = {
    "F32": "float32",
    "BF16": "bfloat16",
    "F16": "float16",
    "F64": "float64",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U8": "uint8",
    "BOOL": "bool",
}


def normalize_safetensors_dtype(raw_dtype: str) -> str:
    """Normalize safetensors (`F32`/`BF16`) or torch (`torch.float32`) dtype strings to torch attr names."""
    key = str(raw_dtype).strip().removeprefix("torch.")
    return _SAFETENSORS_DTYPE_TO_TORCH_NAME.get(key.upper(), key.lower())


def resolve_non_lora_target_dtype(
    hf_key: str,
    base_hf_dtypes: dict[str, str],
    default_dtype: str = "bfloat16",
) -> str:
    """Preserve native base HF dtype for every non-LoRA tensor (e.g., all 48 FP32 Qwen3.5 tensors)."""
    if hf_key in base_hf_dtypes:
        return normalize_safetensors_dtype(base_hf_dtypes[hf_key])
    # Conservative fallback when base_model headers are unavailable (e.g., offline unit tests)
    if hf_key.endswith(("linear_attn.A_log", "linear_attn.norm.weight")):
        return "float32"
    return normalize_safetensors_dtype(default_dtype)


def verify_merged_keys_and_dtypes(
    base_hf_dtypes: dict[str, str],
    merged_dtypes: dict[str, str],
) -> None:
    """Assert merged key set == (base key set minus mtp.*) AND per-key dtype equality."""
    expected_keys = {k for k in base_hf_dtypes if not k.startswith("mtp.")}
    actual_keys = set(merged_dtypes.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing or extra:
        raise ValueError(
            f"Merged safetensors key set mismatch vs base (minus mtp.*): "
            f"missing={len(missing)} ({missing[:5]}), extra={len(extra)} ({extra[:5]})."
        )

    mismatches: list[str] = []
    for key in sorted(expected_keys):
        exp_dt = normalize_safetensors_dtype(base_hf_dtypes[key])
        act_dt = normalize_safetensors_dtype(merged_dtypes[key])
        if act_dt != exp_dt:
            mismatches.append(f"{key}: expected {exp_dt}, got {act_dt}")
    if mismatches:
        raise ValueError(
            f"Merged safetensors per-key dtype mismatch on {len(mismatches)} tensor(s): "
            f"{mismatches[:10]}"
        )


_ASSET_EXTENSIONS: frozenset[str] = frozenset({".json", ".jinja", ".txt", ".model", ".tiktoken"})
_EXCLUDED_ASSET_NAMES: frozenset[str] = frozenset(
    {
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "merge_parity_report.json",
        "mapping.json",
    }
)


def copy_missing_assets_from_dir(src_dir: Path, output_dir: Path) -> list[str]:
    """Copy non-weight config/tokenizer/processor assets missing from `output_dir` using `shutil.copyfile`.

    Never overwrites files already present in `output_dir` and never copies safetensors shard indexes
    or weight files (which are generated fresh during merge).
    """
    copied: list[str] = []
    if not src_dir.is_dir():
        return copied
    output_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_dir.iterdir(), key=lambda p: p.name):
        if not src.is_file():
            continue
        if src.name in _EXCLUDED_ASSET_NAMES or src.suffix.lower() not in _ASSET_EXTENSIONS:
            continue
        dst = output_dir / src.name
        if dst.exists():
            continue
        shutil.copyfile(src, dst)
        copied.append(src.name)
    return copied


def verify_required_model_assets(output_dir: Path) -> None:
    """Assert required config and multimodal processor assets exist so vLLM can load `output_dir`."""
    cfg_path = output_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Merged model directory {output_dir} is missing config.json.")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    architectures = [str(a) for a in (cfg.get("architectures") or [])]
    is_multimodal = bool(cfg.get("vision_config")) or any(
        ("Qwen3_5" in a or "VL" in a) and "ConditionalGeneration" in a for a in architectures
    )
    if is_multimodal and not (output_dir / "preprocessor_config.json").is_file():
        raise FileNotFoundError(
            f"Merged multimodal model directory {output_dir} (architectures={architectures}) "
            "is missing preprocessor_config.json required by vLLM/AutoProcessor."
        )


def sync_missing_base_assets(base_model: str, output_dir: Path) -> list[str]:
    """Copy any missing non-weight config/tokenizer/processor assets from `base_model` into `output_dir`."""
    base_path = Path(base_model)
    if base_path.is_dir():
        src_dir = base_path
    else:
        from huggingface_hub import snapshot_download

        src_dir = Path(
            snapshot_download(
                repo_id=base_model,
                repo_type="model",
                allow_patterns=["*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"],
                ignore_patterns=["model.safetensors.index.json", "pytorch_model.bin.index.json"],
            )
        )
    copied = copy_missing_assets_from_dir(src_dir, output_dir)
    verify_required_model_assets(output_dir)
    return copied


PHASE_B_CHAT_TEMPLATE_SHA256 = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"


def resolve_base_generation_config_path(base_model: str) -> Path | None:
    """Return path to base model's `generation_config.json`, or `None` if the base repo has none."""
    base_path = Path(base_model)
    if base_path.is_dir():
        cand = base_path / "generation_config.json"
        return cand if cand.is_file() else None
    from huggingface_hub import snapshot_download

    snap_dir = Path(
        snapshot_download(
            repo_id=base_model,
            repo_type="model",
            allow_patterns=["generation_config.json"],
        )
    )
    cand = snap_dir / "generation_config.json"
    return cand if cand.is_file() else None


def verify_serving_parity_assets(
    *,
    merged_dir: Path,
    base_generation_config_path: Path | None,
    actual_chat_template_sha: str,
    expected_chat_template_sha: str = PHASE_B_CHAT_TEMPLATE_SHA256,
) -> dict[str, Any]:
    """Fail hard if merged dir's chat_template SHA-256 or generation_config.json diverges from base."""
    if actual_chat_template_sha != expected_chat_template_sha:
        raise ValueError(
            f"Chat template SHA-256 mismatch for {merged_dir}: "
            f"got {actual_chat_template_sha!r}, expected {expected_chat_template_sha!r}."
        )

    merged_gen_path = merged_dir / "generation_config.json"
    if base_generation_config_path is None:
        if merged_gen_path.exists():
            raise ValueError(
                f"Base model has no generation_config.json, but unexpected {merged_gen_path} exists "
                "(could alter vLLM default sampling parameters relative to base)."
            )
        return {
            "chat_template_sha256": actual_chat_template_sha,
            "generation_config_matched_base": True,
            "generation_config_status": "absent_in_both_base_and_merged",
            "generation_config_keys": [],
        }

    if not merged_gen_path.is_file():
        raise FileNotFoundError(f"Merged model directory {merged_dir} is missing generation_config.json.")
    if not base_generation_config_path.is_file():
        raise FileNotFoundError(f"Base generation_config.json not found at {base_generation_config_path}.")

    merged_gen = json.loads(merged_gen_path.read_text(encoding="utf-8"))
    base_gen = json.loads(base_generation_config_path.read_text(encoding="utf-8"))
    if merged_gen != base_gen:
        merged_keys = set(merged_gen.keys())
        base_keys = set(base_gen.keys())
        diff_keys = sorted(
            (merged_keys ^ base_keys)
            | {k for k in (merged_keys & base_keys) if merged_gen[k] != base_gen[k]}
        )
        raise ValueError(
            f"generation_config.json mismatch vs base model for {merged_dir} on keys {diff_keys}: "
            f"merged={merged_gen!r} vs base={base_gen!r}."
        )
    return {
        "chat_template_sha256": actual_chat_template_sha,
        "generation_config_matched_base": True,
        "generation_config_status": "exact_json_match",
        "generation_config_keys": sorted(merged_gen.keys()),
    }


# ---------------------------------------------------------------------------
# Pure-Python / Torch-free helpers (unit-tested locally on CPU)
# ---------------------------------------------------------------------------


def parse_prime_mapping(mapping_path: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    """Parse a `prime-rl` `trainer/mapping.json` file into `(prefix, tensors_spec)`."""
    raw = json.loads(mapping_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "tensors" not in raw:
        raise ValueError(f"Invalid prime-rl mapping.json at {mapping_path}: missing 'tensors'")
    prefix = str(raw.get("prefix", "app.model."))
    tensors = raw["tensors"]
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError(f"Invalid prime-rl mapping.json at {mapping_path}: empty 'tensors'")
    return prefix, tensors


def classify_mapping_entries(
    tensors_spec: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Split `mapping.json` entries into `(lora_entries, view_entries, concat_entries)`."""
    lora_entries: dict[str, dict[str, Any]] = {}
    view_entries: dict[str, dict[str, Any]] = {}
    concat_entries: dict[str, dict[str, Any]] = {}
    for hf_name, spec in tensors_spec.items():
        if "lora_a" in spec and "lora_b" in spec and "base" in spec:
            lora_entries[hf_name] = spec
        elif "concat" in spec:
            concat_entries[hf_name] = spec
        elif "from" in spec:
            view_entries[hf_name] = spec
        else:
            raise ValueError(f"Unsupported mapping.json entry for {hf_name!r}: {spec!r}")
    return lora_entries, view_entries, concat_entries


def merge_lora_weight_arrays(
    base_weight: Any,
    lora_a: Any,
    lora_b: Any,
    scale: float,
) -> Any:
    """Compute exact `prime-rl` LoRA merge `base_weight + scale * (lora_b @ lora_a)` in fp32.

    Works on `torch.Tensor` (cast back to `base_weight.dtype`) or pure-Python 2D float lists
    (so CPU unit tests run cleanly without torch or numpy).
    """
    if hasattr(base_weight, "detach") and hasattr(base_weight, "float"):
        # torch.Tensor path matching prime_rl/trainer/models/layers/lora/base.py:merge_lora_weight
        delta = lora_b.float() @ lora_a.float()
        return delta.mul_(float(scale)).add_(base_weight.float()).to(base_weight.dtype)

    out_dim = len(base_weight)
    in_dim = len(base_weight[0]) if out_dim else 0
    rank = len(lora_a)
    sc = float(scale)
    merged: list[list[float]] = []
    for i in range(out_dim):
        row_out: list[float] = []
        b_row = lora_b[i]
        w_row = base_weight[i]
        for j in range(in_dim):
            dot = sum(float(b_row[r]) * float(lora_a[r][j]) for r in range(rank))
            row_out.append(float(w_row[j]) + sc * dot)
        merged.append(row_out)
    return merged


def select_untrained_base_keys(
    base_weight_map: dict[str, str],
    emitted_keys: set[str],
) -> dict[str, list[str]]:
    """Group non-MTP base-model tensors missing from `emitted_keys` by source shard filename.

    Explicitly excludes `mtp.*` (Multi-Token Prediction heads dropped by `prime-rl`'s
    `conversion_chain`) so no dangling `mtp.*` keys enter the merged safetensors shards or index.
    """
    missing_by_shard: dict[str, list[str]] = {}
    for key, shard_rel in base_weight_map.items():
        if key not in emitted_keys and not key.startswith("mtp."):
            missing_by_shard.setdefault(shard_rel, []).append(key)
    return {shard: sorted(keys) for shard, keys in sorted(missing_by_shard.items())}


def build_safetensors_index(
    shard_to_keys: Sequence[tuple[str, Sequence[str]]],
    *,
    total_size: int,
) -> dict[str, Any]:
    """Build a fresh `model.safetensors.index.json` containing ONLY tensors actually saved."""
    weight_map: dict[str, str] = {}
    for shard_name, keys in shard_to_keys:
        for k in keys:
            if k.startswith("mtp."):
                raise ValueError(f"Refusing to write dropped MTP key {k!r} into safetensors index.")
            weight_map[k] = shard_name
    return {"metadata": {"total_size": int(total_size)}, "weight_map": weight_map}


def summarize_greedy_divergence(
    adapter_entry: dict[str, Any],
    merged_entry: dict[str, Any],
) -> dict[str, Any]:
    """Compare greedy token IDs and compute first-diff + top-5 logit delta diagnostics."""
    a_ids = list(adapter_entry["generated_token_ids"])
    m_ids = list(merged_entry["generated_token_ids"])
    exact = a_ids == m_ids
    first_diff: dict[str, Any] | None = None

    if not exact:
        diff_pos: int | None = None
        for pos in range(min(len(a_ids), len(m_ids))):
            if a_ids[pos] != m_ids[pos]:
                diff_pos = pos
                break
        if diff_pos is None:
            first_diff = {
                "position": min(len(a_ids), len(m_ids)),
                "length_mismatch": True,
                "adapter_len": len(a_ids),
                "merged_len": len(m_ids),
            }
        else:
            first_diff = {
                "position": diff_pos,
                "adapter_token_id": a_ids[diff_pos],
                "merged_token_id": m_ids[diff_pos],
            }
            a_steps = adapter_entry.get("step_top_logits") or []
            m_steps = merged_entry.get("step_top_logits") or []
            if diff_pos < len(a_steps) and diff_pos < len(m_steps):
                a_top = list(a_steps[diff_pos])
                m_top = list(m_steps[diff_pos])
                a_map = {int(x["token_id"]): float(x["logit"]) for x in a_top}
                m_map = {int(x["token_id"]): float(x["logit"]) for x in m_top}
                top5_a = a_top[:5]
                top5_m = m_top[:5]
                union_ids: list[int] = []
                for item in top5_a + top5_m:
                    tid = int(item["token_id"])
                    if tid not in union_ids:
                        union_ids.append(tid)
                union_deltas: list[dict[str, Any]] = []
                common_diffs: list[float] = []
                for tid in union_ids:
                    al = a_map.get(tid)
                    ml = m_map.get(tid)
                    diff_val = abs(al - ml) if (al is not None and ml is not None) else None
                    if diff_val is not None:
                        common_diffs.append(diff_val)
                    union_deltas.append(
                        {
                            "token_id": tid,
                            "adapter_logit": round(al, 5) if al is not None else None,
                            "merged_logit": round(ml, 5) if ml is not None else None,
                            "abs_diff": round(diff_val, 5) if diff_val is not None else None,
                        }
                    )
                first_diff["top5_logit_delta"] = {
                    "max_abs_logit_diff": round(max(common_diffs), 5) if common_diffs else None,
                    "adapter_top1_top2_margin": (
                        round(float(top5_a[0]["logit"]) - float(top5_a[1]["logit"]), 5)
                        if len(top5_a) >= 2
                        else None
                    ),
                    "merged_top1_top2_margin": (
                        round(float(top5_m[0]["logit"]) - float(top5_m[1]["logit"]), 5)
                        if len(top5_m) >= 2
                        else None
                    ),
                    "top5_adapter": top5_a,
                    "top5_merged": top5_m,
                    "union_deltas": union_deltas,
                }

    return {
        "seed": adapter_entry["seed"],
        "scenario_id": adapter_entry["scenario_id"],
        "exact_match": exact,
        "adapter_len": adapter_entry["generated_len"],
        "merged_len": merged_entry["generated_len"],
        "adapter_sha256": adapter_entry["generated_sha256"],
        "merged_sha256": merged_entry["generated_sha256"],
        "first_diff": first_diff,
    }


def evaluate_parity_gate(
    *,
    adapter_val_loss: float,
    merged_val_loss: float,
    loss_tol: float = DEFAULT_LOSS_TOL,
    greedy_comparisons: Sequence[dict[str, Any]],
    base_val_loss: float | None = None,
    trainer_val_loss_step0: float | None = None,
    trainer_val_loss_ckpt: float | None = None,
    trainer_loss_tol: float = DEFAULT_TRAINER_LOSS_TOL,
    trainer_loss_informational: bool = False,
    max_merge_penalty_ratio: float = DEFAULT_MAX_MERGE_PENALTY_RATIO,
) -> dict[str, Any]:
    """Evaluate mandatory pre-eval merge parity gate on relative loss parity + informational greedy outputs.

    Hard-fails on ANY active loss parity failure:
      1. Relative merge-penalty gate (when `base_val_loss` is given and `base - adapter > 1e-6`):
         `(merged_val_loss - adapter_val_loss) <= max_merge_penalty_ratio * (base_val_loss - adapter_val_loss)`
         (default: 10% of the adapter's gain over base). Falls back to `abs(merged - adapter) <= loss_tol`
         only when `base_val_loss` is omitted or adapter gain is non-positive.
      2. If `trainer_val_loss_step0` is given and `not trainer_loss_informational`:
         `abs(base_val_loss - trainer_val_loss_step0) <= trainer_loss_tol`
      3. If `trainer_val_loss_ckpt` is given and `not trainer_loss_informational`:
         `abs(merged_val_loss - trainer_val_loss_ckpt) <= trainer_loss_tol`

    When `trainer_loss_informational=True` (used on full runs where prime-rl validates BEFORE the
    step-N optimizer update while saving `step_N` AFTER it), trainer-loss deltas are logged for
    diagnostics while the relative merge-penalty gate (`loss_passed`) remains the hard gate.

    Greedy 3/3 matching is strictly informational (`greedy_mode="informational"`): divergence details
    are logged, and greedy mismatches never fail the gate.
    """
    loss_abs_diff = abs(float(merged_val_loss) - float(adapter_val_loss))
    loss_rel_diff = loss_abs_diff / max(abs(float(adapter_val_loss)), 1e-12)
    merge_penalty = float(merged_val_loss) - float(adapter_val_loss)
    adapter_gain: float | None = (
        float(base_val_loss) - float(adapter_val_loss) if base_val_loss is not None else None
    )
    if adapter_gain is not None and adapter_gain > 1e-6:
        merge_penalty_mode = "relative_to_adapter_gain"
        merge_penalty_ratio: float | None = merge_penalty / adapter_gain
        loss_ok = merge_penalty <= float(max_merge_penalty_ratio) * adapter_gain
    else:
        merge_penalty_mode = "absolute_fallback"
        merge_penalty_ratio = None
        loss_ok = loss_abs_diff <= float(loss_tol)

    trainer_step0_abs_diff: float | None = None
    if trainer_val_loss_step0 is not None:
        if base_val_loss is None:
            trainer_step0_ok = False
        else:
            trainer_step0_abs_diff = abs(float(base_val_loss) - float(trainer_val_loss_step0))
            trainer_step0_ok = trainer_step0_abs_diff <= float(trainer_loss_tol)
    else:
        trainer_step0_ok = True

    trainer_ckpt_abs_diff: float | None = None
    adapter_vs_trainer_ckpt_abs_diff: float | None = None
    if trainer_val_loss_ckpt is not None:
        trainer_ckpt_abs_diff = abs(float(merged_val_loss) - float(trainer_val_loss_ckpt))
        adapter_vs_trainer_ckpt_abs_diff = abs(float(adapter_val_loss) - float(trainer_val_loss_ckpt))
        trainer_ckpt_ok = trainer_ckpt_abs_diff <= float(trainer_loss_tol)
    else:
        trainer_ckpt_ok = True

    if trainer_loss_informational:
        all_loss_passed = bool(loss_ok)
    else:
        all_loss_passed = bool(loss_ok and trainer_step0_ok and trainer_ckpt_ok)

    exact_matches = sum(1 for g in greedy_comparisons if bool(g.get("exact_match")))
    greedy_ok = len(greedy_comparisons) > 0 and exact_matches == len(greedy_comparisons)
    greedy_status = "exact_match" if greedy_ok else "informational_mismatch"

    return {
        "passed": all_loss_passed,
        "loss_reduction_formula": "token_weighted_global_mean_ce_over_loss_mask",
        "trainer_loss_mode": "informational" if trainer_loss_informational else "gated",
        "merge_penalty_mode": merge_penalty_mode,
        "adapter_val_loss": round(float(adapter_val_loss), 6),
        "merged_val_loss": round(float(merged_val_loss), 6),
        "adapter_gain": round(adapter_gain, 6) if adapter_gain is not None else None,
        "merge_penalty": round(merge_penalty, 6),
        "merge_penalty_ratio": round(merge_penalty_ratio, 6) if merge_penalty_ratio is not None else None,
        "max_merge_penalty_ratio": float(max_merge_penalty_ratio),
        "loss_abs_diff": round(loss_abs_diff, 6),
        "loss_rel_diff": round(loss_rel_diff, 6),
        "loss_tol": float(loss_tol),
        "loss_passed": loss_ok,
        "base_val_loss": round(float(base_val_loss), 6) if base_val_loss is not None else None,
        "trainer_val_loss_step0": (
            round(float(trainer_val_loss_step0), 6) if trainer_val_loss_step0 is not None else None
        ),
        "trainer_step0_abs_diff": (
            round(trainer_step0_abs_diff, 6) if trainer_step0_abs_diff is not None else None
        ),
        "trainer_step0_passed": trainer_step0_ok,
        "trainer_val_loss_ckpt": (
            round(float(trainer_val_loss_ckpt), 6) if trainer_val_loss_ckpt is not None else None
        ),
        "trainer_ckpt_abs_diff": (
            round(trainer_ckpt_abs_diff, 6) if trainer_ckpt_abs_diff is not None else None
        ),
        "adapter_vs_trainer_ckpt_abs_diff": (
            round(adapter_vs_trainer_ckpt_abs_diff, 6)
            if adapter_vs_trainer_ckpt_abs_diff is not None
            else None
        ),
        "trainer_ckpt_passed": trainer_ckpt_ok,
        "trainer_loss_tol": float(trainer_loss_tol),
        "greedy_mode": "informational",
        "greedy_status": greedy_status,
        "greedy_exact_matches": exact_matches,
        "greedy_total": len(greedy_comparisons),
        "greedy_passed": greedy_ok,
        "greedy_comparisons": list(greedy_comparisons),
    }


def _drop_null_fields(value: Any, path: tuple[str, ...] = ()) -> Any:
    """Mirror `prime_rl.trainer.sft.data._drop_null_fields` verbatim."""
    if path[-3:] == ("tool_calls", "function", "arguments"):
        return value
    if isinstance(value, dict):
        return {k: _drop_null_fields(v, (*path, k)) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_null_fields(v, path) for v in value]
    return value


def _build_fixed_greedy_prompts(
    seeds: Sequence[int] = DEFAULT_GREEDY_SEEDS,
    *,
    split: str = "val",
    difficulty: str = "messy_compound",
) -> list[dict[str, Any]]:
    """Build deterministic Stage 3 `val/messy_compound` prompt payloads for greedy parity verification."""
    from cosmreg.env import CosmRegEnv
    from cosmreg.generator.engine import CosmRegScenarioGenerator
    from cosmreg.rules.engine import RuleEngine

    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(
        rule_engine=engine,
        default_difficulty=difficulty,  # type: ignore[arg-type]
        default_split=split,  # type: ignore[arg-type]
    )
    prompts: list[dict[str, Any]] = []
    for seed in seeds:
        sc = gen.generate(seed=seed, difficulty=difficulty, split=split)  # type: ignore[arg-type]
        env = CosmRegEnv(
            scenarios=[sc],
            rule_engine=engine,
            gate2_mode=True,
            enable_text_search=True,
            workspace_difficulty="auto",
            regulation_mode="raw_statute",
            max_turns=28,
            max_tool_calls=55,
        )
        obs, _ = env.reset(scenario_id=sc.scenario_id)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in env.get_tool_definitions()
        ]
        prompts.append(
            {
                "seed": seed,
                "scenario_id": sc.scenario_id,
                "messages": [
                    {"role": "system", "content": obs.system_prompt},
                    {"role": "user", "content": obs.user_prompt},
                ],
                "tools": tools,
            }
        )
    return prompts


# ---------------------------------------------------------------------------
# PyTorch / DCP Merge + GPU Parity Verification
# ---------------------------------------------------------------------------


def _resolve_dcp_dir(ckpt_dir: Path) -> tuple[Path, Path]:
    """Return `(step_dir, dcp_dir)` for a `prime-rl` checkpoint directory."""
    if (ckpt_dir / "trainer" / ".metadata").is_file():
        return ckpt_dir, ckpt_dir / "trainer"
    if (ckpt_dir / ".metadata").is_file():
        return ckpt_dir.parent, ckpt_dir
    raise FileNotFoundError(
        f"No prime-rl DCP checkpoint (.metadata) found under {ckpt_dir} or {ckpt_dir / 'trainer'}"
    )


def _read_dcp_tensors(dcp_dir: Path, fqns: Sequence[str]) -> dict[str, Any]:
    """Load the requested tensor FQNs from a PyTorch DCP directory onto CPU."""
    import torch
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.state_dict_loader import load as dcp_load

    reader = FileSystemReader(dcp_dir)
    metadata = reader.read_metadata()
    state_dict: dict[str, torch.Tensor] = {}
    for fqn in fqns:
        if fqn not in metadata.state_dict_metadata:
            raise KeyError(f"Tensor {fqn!r} not found in DCP metadata at {dcp_dir}")
        tmeta = metadata.state_dict_metadata[fqn]
        state_dict[fqn] = torch.empty(tmeta.size, dtype=tmeta.properties.dtype, device="cpu")
    dcp_load(state_dict, storage_reader=reader)
    return state_dict


def _extract_view(tensor: Any, index: Sequence[int]) -> Any:
    out = tensor
    for i in index:
        out = out[int(i)]
    return out


def merge_prime_rl_lora_checkpoint(
    *,
    ckpt_dir: Path,
    output_dir: Path,
    base_model: str | None = None,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
) -> tuple[dict[str, tuple[Any, Any, float]], dict[str, Any]]:
    """Merge a `prime-rl` LoRA DCP checkpoint into standalone HF BF16 shards.

    Returns `(lora_adapters_by_hf_weight_key, export_summary)` where each value in
    `lora_adapters_by_hf_weight_key` is `(lora_A_cpu, lora_B_cpu, scale)` for parity verification.
    """
    import torch
    from safetensors.torch import save_file

    step_dir, dcp_dir = _resolve_dcp_dir(ckpt_dir)
    mapping_path = dcp_dir / "mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(
            f"Missing {mapping_path}; prime-rl writes mapping.json for supported LoRA checkpoints."
        )

    prefix, tensors_spec = parse_prime_mapping(mapping_path)
    lora_entries, view_entries, concat_entries = classify_mapping_entries(tensors_spec)

    # Collect all required DCP keys
    needed_fqns: set[str] = set()
    for spec in view_entries.values():
        needed_fqns.add(prefix + spec["from"])
    for spec in lora_entries.values():
        needed_fqns.add(prefix + spec["base"]["from"])
        needed_fqns.add(prefix + spec["lora_a"]["from"])
        needed_fqns.add(prefix + spec["lora_b"]["from"])
    for spec in concat_entries.values():
        for part in spec["concat"]:
            if "lora_a" in part:
                needed_fqns.add(prefix + part["base"]["from"])
                needed_fqns.add(prefix + part["lora_a"]["from"])
                needed_fqns.add(prefix + part["lora_b"]["from"])
            else:
                needed_fqns.add(prefix + part["from"])

    print(
        f"Loading {len(needed_fqns)} DCP tensors ({len(lora_entries)} LoRA-adapted HF weights) "
        f"from {dcp_dir}..."
    )
    loaded = _read_dcp_tensors(dcp_dir, sorted(needed_fqns))

    lora_adapters: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy config, generation_config, tokenizer, and processor files from step_dir, then fill any
    # missing non-weight assets (e.g., preprocessor_config.json / video_preprocessor_config.json
    # omitted by text-only prime-rl checkpoints on Qwen3.5) from base_model.
    copied_step_assets = copy_missing_assets_from_dir(step_dir, output_dir)
    copied_base_assets: list[str] = []
    if base_model:
        copied_base_assets = sync_missing_base_assets(base_model, output_dir)
        if copied_base_assets:
            print(f"Copied missing base-model assets into {output_dir}: {copied_base_assets}")
    else:
        verify_required_model_assets(output_dir)

    # Ensure config.json declares bfloat16 dtype cleanly
    cfg_path = output_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.pop("torch_dtype", None)
        cfg["dtype"] = "bfloat16"
        cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Inspect native base HF safetensors dtypes (header-only, zero tensor allocation) so EVERY non-LoRA
    # tensor preserves its exact native dtype (e.g. all 48 FP32 tensors on Qwen/Qwen3.5-9B:
    # 24 linear_attn.A_log + 24 linear_attn.norm.weight). FATAL when base_model is provided.
    base_wmap: dict[str, str] = {}
    base_hf_dtypes: dict[str, str] = {}
    if base_model:
        from safetensors import safe_open
        from transformers.utils import cached_file

        safe_index_name = "model.safetensors.index.json"
        safe_single_name = "model.safetensors"

        idx_file: str | None = None
        try:
            idx_file = cached_file(base_model, safe_index_name)
        except OSError:
            idx_file = None

        if idx_file is not None:
            base_wmap = json.loads(Path(idx_file).read_text(encoding="utf-8")).get("weight_map", {})
            if not base_wmap:
                raise RuntimeError(f"Empty weight_map in {idx_file} for base model {base_model!r}.")
            by_shard: dict[str, list[str]] = {}
            for k, rel in base_wmap.items():
                by_shard.setdefault(rel, []).append(k)
            for shard_rel, keys in sorted(by_shard.items()):
                shard_path = cached_file(base_model, shard_rel)
                with safe_open(shard_path, framework="pt", device="cpu") as sf:
                    for k in keys:
                        base_hf_dtypes[k] = normalize_safetensors_dtype(sf.get_slice(k).get_dtype())
        else:
            # Single-shard model fallback (fatal if missing too!)
            single_path = cached_file(base_model, safe_single_name)
            with safe_open(single_path, framework="pt", device="cpu") as sf:
                for k in list(sf.keys()):
                    base_wmap[k] = safe_single_name
                    base_hf_dtypes[k] = normalize_safetensors_dtype(sf.get_slice(k).get_dtype())

        if not base_hf_dtypes:
            raise RuntimeError(
                f"Failed to read any safetensors header dtypes for --base-model {base_model!r}."
            )

    # Stream merged HF tensors into bounded safetensors shards
    shards_buffer: list[dict[str, torch.Tensor]] = []
    current_shard: dict[str, torch.Tensor] = {}
    current_bytes = 0
    total_size = 0
    saved_dtypes: dict[str, str] = {}
    preserved_fp32_keys: list[str] = []
    rounding_dw_rmses: list[float] = []
    rounding_changed_fracs: list[float] = []
    rounding_norm_ratios: list[float] = []
    rounding_cosines: list[float] = []

    def _resolve_part(part: dict[str, Any], hf_key: str) -> torch.Tensor:
        if "lora_a" in part:
            w_base = _extract_view(loaded[prefix + part["base"]["from"]], part["base"].get("index", []))
            la = _extract_view(loaded[prefix + part["lora_a"]["from"]], part["lora_a"].get("index", []))
            lb = _extract_view(loaded[prefix + part["lora_b"]["from"]], part["lora_b"].get("index", []))
            scale = float(part["scale"])
            lora_adapters[hf_key] = (la.detach().cpu(), lb.detach().cpu(), scale)
            merged_raw = merge_lora_weight_arrays(w_base, la, lb, scale)
            target_dtype_name = resolve_non_lora_target_dtype(hf_key, base_hf_dtypes, default_dtype="bfloat16")
            target_dtype = getattr(torch, target_dtype_name, torch.bfloat16)
            merged_cast = merged_raw.to(target_dtype).contiguous()
            if len(rounding_dw_rmses) < 32:
                dw = (lb.float() @ la.float()).mul_(scale)
                w_cast = w_base.to(target_dtype)
                actual_diff = merged_cast.float() - w_cast.float()
                rounding_dw_rmses.append(float(dw.pow(2).mean().sqrt().item()))
                rounding_changed_fracs.append(float((merged_cast != w_cast).float().mean().item()))
                dw_norm = float(dw.norm().item())
                act_norm = float(actual_diff.norm().item())
                if dw_norm > 0.0:
                    rounding_norm_ratios.append(act_norm / dw_norm)
                    if act_norm > 0.0:
                        rounding_cosines.append(float((actual_diff * dw).sum().item() / (act_norm * dw_norm)))
            return merged_cast
        t = _extract_view(loaded[prefix + part["from"]], part.get("index", []))
        if not t.is_floating_point():
            return t.contiguous()
        target_dtype_name = resolve_non_lora_target_dtype(hf_key, base_hf_dtypes, default_dtype="bfloat16")
        target_dtype = getattr(torch, target_dtype_name, torch.bfloat16)
        if target_dtype == torch.float32:
            preserved_fp32_keys.append(hf_key)
        return t.to(target_dtype).contiguous()

    for hf_name in sorted(tensors_spec):
        spec = tensors_spec[hf_name]
        if "concat" in spec:
            parts = [_resolve_part(p, f"{hf_name}[{i}]") for i, p in enumerate(spec["concat"])]
            tensor = torch.cat(parts, dim=int(spec["dim"])).contiguous()
        else:
            tensor = _resolve_part(spec, hf_name)

        saved_dtypes[hf_name] = normalize_safetensors_dtype(str(tensor.dtype))
        nbytes = tensor.numel() * tensor.element_size()
        if current_shard and current_bytes + nbytes > max_shard_bytes:
            shards_buffer.append(current_shard)
            current_shard = {}
            current_bytes = 0
        current_shard[hf_name] = tensor
        current_bytes += nbytes
        total_size += nbytes

    # Copy any untrained base-model tensors omitted by text-only prime-rl (e.g., Qwen3.5 vision_tower)
    # in their EXACT native base HF dtype so vLLM/HF load the merged dir as a drop-in replacement.
    # Fatal if base_model was specified and any untrained shard cannot be read.
    copied_untrained_keys = 0
    if base_model and base_wmap:
        from safetensors import safe_open
        from transformers.utils import cached_file

        missing_by_shard = select_untrained_base_keys(base_wmap, set(tensors_spec.keys()))
        for shard_rel, keys in missing_by_shard.items():
            shard_path = cached_file(base_model, shard_rel)
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for k in keys:
                    t = sf.get_tensor(k).contiguous()
                    if t.dtype == torch.float32:
                        preserved_fp32_keys.append(k)
                    saved_dtypes[k] = normalize_safetensors_dtype(str(t.dtype))
                    nbytes = t.numel() * t.element_size()
                    if current_shard and current_bytes + nbytes > max_shard_bytes:
                        shards_buffer.append(current_shard)
                        current_shard = {}
                        current_bytes = 0
                    current_shard[k] = t
                    current_bytes += nbytes
                    total_size += nbytes
                    copied_untrained_keys += 1

    if current_shard:
        shards_buffer.append(current_shard)

    # Strict pre-write assertion: merged key set == (base key set minus mtp.*) AND per-key dtype equality
    if base_model:
        verify_merged_keys_and_dtypes(base_hf_dtypes, saved_dtypes)

    num_shards = len(shards_buffer)
    shard_to_keys: list[tuple[str, list[str]]] = []
    for idx, shard_dict in enumerate(shards_buffer, start=1):
        shard_name = (
            "model.safetensors"
            if num_shards == 1
            else f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
        )
        save_file(shard_dict, str(output_dir / shard_name), metadata={"format": "pt"})
        shard_to_keys.append((shard_name, sorted(shard_dict.keys())))

    index_obj = build_safetensors_index(shard_to_keys, total_size=total_size)
    weight_map = index_obj["weight_map"]
    if num_shards > 1:
        (output_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    loaded.clear()
    shards_buffer.clear()
    gc.collect()

    bf16_rounding_summary: dict[str, Any] = {}
    if rounding_dw_rmses:
        sorted_rms = sorted(rounding_dw_rmses)
        bf16_rounding_summary = {
            "sample_layers": len(rounding_dw_rmses),
            "deltaW_rms_median": sorted_rms[len(sorted_rms) // 2],
            "mean_frac_elements_changed": sum(rounding_changed_fracs) / len(rounding_changed_fracs),
            "mean_norm_ratio_actual_over_dw": (
                sum(rounding_norm_ratios) / len(rounding_norm_ratios) if rounding_norm_ratios else None
            ),
            "mean_cosine_actual_vs_dw": (
                sum(rounding_cosines) / len(rounding_cosines) if rounding_cosines else None
            ),
        }

    summary = {
        "ckpt_dir": str(ckpt_dir),
        "output_dir": str(output_dir),
        "total_hf_tensors": len(weight_map),
        "lora_adapted_tensors": len(lora_adapters),
        "copied_untrained_base_tensors": copied_untrained_keys,
        "base_hf_dtypes_inspected": len(base_hf_dtypes),
        "dtype_and_keyset_verified": bool(base_model),
        "copied_assets_from_step_dir": copied_step_assets,
        "copied_assets_from_base_model": copied_base_assets,
        "preserved_fp32_tensors": len(preserved_fp32_keys),
        "preserved_fp32_keys_sample": sorted(preserved_fp32_keys)[:10],
        "bf16_merge_rounding": bf16_rounding_summary,
        "num_shards": num_shards,
        "total_bytes": total_size,
    }
    print(
        f"Saved {len(weight_map)} HF tensors across {num_shards} shard(s) "
        f"(preserved {len(preserved_fp32_keys)} native FP32 non-LoRA tensors; "
        f"dtype_and_keyset_verified={bool(base_model)})."
    )
    return lora_adapters, summary


def _attach_unmerged_lora_hooks(
    model: Any,
    lora_adapters: dict[str, tuple[Any, Any, float]],
) -> list[Any]:
    """Attach forward hooks computing exact `prime-rl` `base(x) + scale * ((x @ A.T) @ B.T)`."""
    import torch

    named_modules = dict(model.named_modules())
    handles: list[Any] = []
    matched = 0

    for hf_weight_key, (lora_a_cpu, lora_b_cpu, scale) in lora_adapters.items():
        if not hf_weight_key.endswith(".weight"):
            raise ValueError(f"Expected adapted HF key to end with '.weight', got {hf_weight_key!r}")
        mod_name = hf_weight_key[: -len(".weight")]
        candidates = [
            mod_name,
            mod_name.replace("model.language_model.", "model."),
            f"model.language_model.{mod_name.removeprefix('model.')}",
        ]
        target_mod = None
        for cand in candidates:
            if cand in named_modules:
                target_mod = named_modules[cand]
                break
        if target_mod is None:
            raise KeyError(
                f"Could not find nn.Module matching adapted weight {hf_weight_key!r} "
                f"(tried {candidates})"
            )

        param_dev = target_mod.weight.device
        param_dtype = target_mod.weight.dtype
        la = lora_a_cpu.to(device=param_dev, dtype=param_dtype)
        lb = lora_b_cpu.to(device=param_dev, dtype=param_dtype)
        sc = float(scale)

        def _make_hook(
            a_mat: torch.Tensor, b_mat: torch.Tensor, scaling: float
        ) -> Any:
            def _hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> Any:
                x = inputs[0]
                x2d = x.reshape(-1, x.shape[-1])
                delta = (x2d @ a_mat.T) @ b_mat.T
                return output + scaling * delta.reshape(*x.shape[:-1], -1)

            return _hook

        handles.append(target_mod.register_forward_hook(_make_hook(la, lb, sc)))
        matched += 1

    print(f"Attached {matched}/{len(lora_adapters)} unmerged LoRA forward hooks for parity check.")
    return handles


def _compute_heldout_loss(
    model: Any,
    val_samples: Sequence[dict[str, Any]],
    *,
    logit_chunk_size: int = 1024,
) -> float:
    """Compute exact token-weighted mean cross-entropy over `loss_mask` tokens (matches prime-rl).

    Projects only `loss_mask` hidden states through `model.lm_head` in chunks of `logit_chunk_size`
    tokens so full `[seq_len, vocab=248320]` logits (~12+ GB) are never materialized in VRAM.
    """
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    total_loss_sum = 0.0
    total_tokens = 0
    has_backbone_and_head = hasattr(model, "model") and hasattr(model, "lm_head")

    with torch.no_grad():
        for sample in val_samples:
            input_ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
            target_ids = torch.tensor(sample["target_ids"], dtype=torch.long, device=device)
            loss_mask = torch.tensor(sample["loss_mask"], dtype=torch.bool, device=device)
            masked_targets = target_ids[loss_mask]
            if masked_targets.numel() == 0:
                continue

            if has_backbone_and_head:
                hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[0]
                masked_hidden = hidden[loss_mask]
                for start in range(0, masked_hidden.shape[0], logit_chunk_size):
                    end = start + logit_chunk_size
                    chunk_logits = model.lm_head(masked_hidden[start:end]).float()
                    loss_sum = F.cross_entropy(
                        chunk_logits, masked_targets[start:end], reduction="sum"
                    )
                    total_loss_sum += float(loss_sum.item())
                del hidden, masked_hidden
            else:
                logits = model(input_ids=input_ids, use_cache=False).logits[0]
                masked_logits = logits[loss_mask].float()
                loss_sum = F.cross_entropy(masked_logits, masked_targets, reduction="sum")
                total_loss_sum += float(loss_sum.item())
                del logits, masked_logits

            total_tokens += int(masked_targets.numel())

    if total_tokens == 0:
        raise RuntimeError("No trainable tokens found in validation samples!")
    return total_loss_sum / float(total_tokens)


def _run_greedy_prompts(
    model: Any,
    tokenizer: Any,
    rendered_prompt_ids: Sequence[tuple[int, str, list[int]]],
    *,
    max_new_tokens: int = 256,
    top_k_logits: int = 10,
) -> list[dict[str, Any]]:
    """Run deterministic greedy decoding (`do_sample=False`) capturing token IDs + top-k step logits."""
    import torch

    device = next(model.parameters()).device
    outputs: list[dict[str, Any]] = []
    with torch.no_grad():
        for seed, scenario_id, prompt_ids in rendered_prompt_ids:
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            gen_out = model.generate(
                input_ids=inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            seq = gen_out.sequences[0]
            new_ids = [int(x) for x in seq[len(prompt_ids) :].tolist()]
            step_top_logits: list[list[dict[str, Any]]] = []
            for score_tensor in gen_out.scores or ():
                vals, idxs = torch.topk(score_tensor[0].float(), k=min(top_k_logits, score_tensor.shape[-1]))
                step_top_logits.append(
                    [
                        {"token_id": int(tid), "logit": round(float(val), 5)}
                        for val, tid in zip(vals.tolist(), idxs.tolist(), strict=True)
                    ]
                )
            text = tokenizer.decode(new_ids, skip_special_tokens=False)
            outputs.append(
                {
                    "seed": seed,
                    "scenario_id": scenario_id,
                    "prompt_len": len(prompt_ids),
                    "generated_token_ids": new_ids,
                    "generated_len": len(new_ids),
                    "generated_sha256": hashlib.sha256(
                        json.dumps(new_ids).encode("utf-8")
                    ).hexdigest(),
                    "step_top_logits": step_top_logits,
                    "preview": text[:200],
                }
            )
    return outputs


def _prepare_val_samples_and_greedy_prompts(
    *,
    tokenizer: Any,
    val_jsonl: Path,
    seq_len: int,
    greedy_seeds: Sequence[int],
    max_val_rows: int | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[int, str, list[int]]]]:
    from renderers import Qwen35RendererConfig
    from renderers.base import build_training_sample, create_renderer

    renderer = create_renderer(tokenizer, Qwen35RendererConfig(enable_thinking=True))
    val_samples: list[dict[str, Any]] = []
    lines = [ln for ln in val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_val_rows is not None:
        lines = lines[:max_val_rows]
    for raw in lines:
        row = json.loads(raw)
        msgs = [_drop_null_fields(m) for m in row["messages"]]
        tools = [_drop_null_fields(t) for t in row.get("tools") or []]
        sample = build_training_sample(renderer, msgs, tools=tools, ensure_final_stop=True)
        ids = list(sample.token_ids)
        mask = list(sample.loss_mask)
        inp = ids[:-1][:seq_len]
        tgt = ids[1:][:seq_len]
        msk = mask[1:][:seq_len]
        val_samples.append({"input_ids": inp, "target_ids": tgt, "loss_mask": msk})

    greedy_prompts = _build_fixed_greedy_prompts(seeds=greedy_seeds)
    rendered_greedy: list[tuple[int, str, list[int]]] = []
    for p in greedy_prompts:
        pids = renderer.render_ids(p["messages"], tools=p["tools"], add_generation_prompt=True)
        rendered_greedy.append((int(p["seed"]), str(p["scenario_id"]), list(pids)))
    return val_samples, rendered_greedy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Merge a prime-rl LoRA DCP checkpoint into standalone HF BF16 weights and verify "
            "held-out loss parity against BOTH unmerged adapter AND trainer-logged val losses."
        )
    )
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="prime-rl checkpoint dir (step_N)")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-9B", help="Base HF model ID or path")
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        default=Path("data_rl/stage3/sft_qwen35_reasoning/validation.jsonl"),
        help="Held-out validation JSONL (default: 50 messy_compound oracle traces).",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Merged standalone HF BF16 dir")
    parser.add_argument("--seq-len", type=int, default=32768)
    parser.add_argument("--max-val-rows", type=int, default=None, help="Optional cap for quick dry tests")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--loss-tol", type=float, default=DEFAULT_LOSS_TOL)
    parser.add_argument(
        "--max-merge-penalty-ratio",
        type=float,
        default=DEFAULT_MAX_MERGE_PENALTY_RATIO,
        help=(
            "Relative merge-penalty gate: require (merged - adapter) <= ratio * (base - adapter) "
            f"(default: {DEFAULT_MAX_MERGE_PENALTY_RATIO}, i.e. 10%% of adapter gain)."
        ),
    )
    parser.add_argument(
        "--expected-transformers-version",
        default=None,
        help="Optional strict check asserting transformers.__version__ equals this exact version (e.g. 5.22.2).",
    )
    parser.add_argument(
        "--trainer-val-loss-step1",
        "--trainer-val-loss-step0",
        dest="trainer_val_loss_step0",
        type=float,
        default=None,
        help=(
            "Trainer-logged untrained base validation loss (logged as 'Validation | Step 1' in "
            "prime-rl@ae84c92; compared against unadapted base model)."
        ),
    )
    parser.add_argument(
        "--trainer-val-loss-ckpt",
        type=float,
        default=None,
        help=(
            "Trainer-logged validation loss for this checkpoint (e.g. 'Validation | Step 3' for "
            "checkpoints/step_2; compared against standalone merged/hooked model)."
        ),
    )
    parser.add_argument(
        "--trainer-loss-tol",
        type=float,
        default=DEFAULT_TRAINER_LOSS_TOL,
        help=f"Tolerance for HF standalone vs. prime-rl trainer logged val loss (default: {DEFAULT_TRAINER_LOSS_TOL}).",
    )
    parser.add_argument(
        "--trainer-loss-informational",
        action="store_true",
        help=(
            "Log trainer-loss deltas as informational diagnostics only; relative merge-penalty gate "
            "(--max-merge-penalty-ratio) stays the hard gate."
        ),
    )
    parser.add_argument(
        "--require-trainer-val-loss",
        action="store_true",
        help="Fail loudly (exit 2) if --trainer-val-loss-step1/--trainer-val-loss-step0 or --trainer-val-loss-ckpt is omitted.",
    )
    parser.add_argument(
        "--greedy-seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_GREEDY_SEEDS),
        help="Fixed val/messy_compound seeds for informational greedy diagnostics (default: 100000 100001 100002).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.require_trainer_val_loss and (
        args.trainer_val_loss_step0 is None or args.trainer_val_loss_ckpt is None
    ):
        print(
            "ERROR: --require-trainer-val-loss is set, but --trainer-val-loss-step1 and/or "
            "--trainer-val-loss-ckpt was not provided.",
            file=sys.stderr,
        )
        return 2

    import safetensors
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    runtime_env = {
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "safetensors_version": safetensors.__version__,
    }
    print(
        f"Merge/parity runtime: python={runtime_env['python_executable']} | "
        f"torch={runtime_env['torch_version']} | transformers={runtime_env['transformers_version']} | "
        f"safetensors={runtime_env['safetensors_version']}"
    )
    if (
        args.expected_transformers_version
        and transformers.__version__ != args.expected_transformers_version
    ):
        print(
            f"ERROR: transformers=={transformers.__version__} does not match expected "
            f"{args.expected_transformers_version}!",
            file=sys.stderr,
        )
        return 2

    lora_adapters, merge_summary = merge_prime_rl_lora_checkpoint(
        ckpt_dir=args.ckpt_dir,
        output_dir=args.output_dir,
        base_model=args.base_model,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(args.output_dir))
    val_samples, rendered_greedy = _prepare_val_samples_and_greedy_prompts(
        tokenizer=tokenizer,
        val_jsonl=args.val_jsonl,
        seq_len=args.seq_len,
        greedy_seeds=args.greedy_seeds,
        max_val_rows=args.max_val_rows,
    )

    # 1. Load base model once: ALWAYS score unadapted base (needed for relative merge-penalty gate),
    #    then attach unmerged LoRA hooks and score adapter.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading base model {args.base_model} onto {device}...")
    base_m = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
    ).to(device)
    base_m.eval()

    print(f"Computing unadapted base held-out loss across all {len(val_samples)} validation rows...")
    base_val_loss = _compute_heldout_loss(base_m, val_samples)

    print(f"Attaching {len(lora_adapters)} unmerged LoRA hooks for adapter parity check...")
    handles = _attach_unmerged_lora_hooks(base_m, lora_adapters)
    adapter_val_loss = _compute_heldout_loss(base_m, val_samples)
    adapter_greedy = _run_greedy_prompts(
        base_m, tokenizer, rendered_greedy, max_new_tokens=args.max_new_tokens
    )
    for h in handles:
        h.remove()
    del handles, base_m, lora_adapters
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Evaluate freshly reloaded standalone merged HF model (never holding both models in VRAM)
    print(f"Reloading merged standalone HF model from {args.output_dir} onto {device}...")
    merged_m = AutoModelForCausalLM.from_pretrained(
        str(args.output_dir),
        dtype=torch.bfloat16,
    ).to(device)
    merged_m.eval()
    merged_val_loss = _compute_heldout_loss(merged_m, val_samples)
    merged_greedy = _run_greedy_prompts(
        merged_m, tokenizer, rendered_greedy, max_new_tokens=args.max_new_tokens
    )
    del merged_m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Compare greedy token IDs + top-5 logit delta diagnostics (strictly informational)
    greedy_comparisons = [
        summarize_greedy_divergence(ag, mg)
        for ag, mg in zip(adapter_greedy, merged_greedy, strict=True)
    ]

    gate = evaluate_parity_gate(
        adapter_val_loss=adapter_val_loss,
        merged_val_loss=merged_val_loss,
        loss_tol=args.loss_tol,
        greedy_comparisons=greedy_comparisons,
        base_val_loss=base_val_loss,
        trainer_val_loss_step0=args.trainer_val_loss_step0,
        trainer_val_loss_ckpt=args.trainer_val_loss_ckpt,
        trainer_loss_tol=args.trainer_loss_tol,
        trainer_loss_informational=bool(args.trainer_loss_informational),
        max_merge_penalty_ratio=args.max_merge_penalty_ratio,
    )
    report = {
        "runtime_env": runtime_env,
        "merge_summary": merge_summary,
        "val_jsonl": str(args.val_jsonl),
        "val_rows_scored": len(val_samples),
        "parity_gate": gate,
    }
    report_path = args.output_dir / "merge_parity_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if gate["passed"] else "FAIL"
    tmode = gate["trainer_loss_mode"]
    extra_bits: list[str] = []
    if gate["trainer_val_loss_step0"] is not None:
        extra_bits.append(
            f"base_vs_trainer_step1[{tmode}]={gate['base_val_loss']:.6f} vs {gate['trainer_val_loss_step0']:.6f} "
            f"(abs_diff={gate['trainer_step0_abs_diff']:.6f}, tol={gate['trainer_loss_tol']}, "
            f"ok={gate['trainer_step0_passed']})"
        )
    if gate["trainer_val_loss_ckpt"] is not None:
        extra_bits.append(
            f"hooks_vs_trainer_ckpt[{tmode}]={gate['adapter_val_loss']:.6f} vs {gate['trainer_val_loss_ckpt']:.6f} "
            f"(abs_diff={gate['adapter_vs_trainer_ckpt_abs_diff']:.6f}) | "
            f"merged_vs_trainer_ckpt[{tmode}]={gate['merged_val_loss']:.6f} vs {gate['trainer_val_loss_ckpt']:.6f} "
            f"(abs_diff={gate['trainer_ckpt_abs_diff']:.6f}, tol={gate['trainer_loss_tol']}, "
            f"ok={gate['trainer_ckpt_passed']})"
        )
    extra_str = (" | " + " | ".join(extra_bits)) if extra_bits else ""
    ratio_str = (
        f"penalty_ratio={gate['merge_penalty_ratio'] * 100:.2f}%<={gate['max_merge_penalty_ratio'] * 100:.1f}%"
        if gate["merge_penalty_ratio"] is not None
        else f"abs_tol={gate['loss_tol']}"
    )
    print(
        f"[{status}] LoRA merge parity ({args.output_dir}): "
        f"base={gate['base_val_loss']:.6f}, hooks={gate['adapter_val_loss']:.6f}, "
        f"merged={gate['merged_val_loss']:.6f}, abs_diff={gate['loss_abs_diff']:.6f}, "
        f"penalty={gate['merge_penalty']:+.6f} ({ratio_str}, ok={gate['loss_passed']})"
        f"{extra_str} | greedy[info]={gate['greedy_exact_matches']}/{gate['greedy_total']} ({gate['greedy_status']})"
    )
    if not gate["greedy_passed"]:
        print(
            "INFO: Greedy 3/3 is informational only (never fails the gate); divergence details:"
        )
        for gc_item in gate["greedy_comparisons"]:
            if not gc_item["exact_match"]:
                fd = gc_item.get("first_diff") or {}
                t5 = fd.get("top5_logit_delta") or {}
                print(
                    f"  seed={gc_item['seed']} ({gc_item['scenario_id']}): "
                    f"pos={fd.get('position')}, adapter_tok={fd.get('adapter_token_id')}, "
                    f"merged_tok={fd.get('merged_token_id')}, "
                    f"max_top5_logit_diff={t5.get('max_abs_logit_diff')}, "
                    f"margins=(adapter={t5.get('adapter_top1_top2_margin')}, merged={t5.get('merged_top1_top2_margin')})"
                )
    print(f"Saved merge parity report -> {report_path}")
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
