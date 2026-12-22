#!/usr/bin/env python3
"""Phase D Pre-Flight Verification: Real step_160 LoRA Logprob Parity + Seed Disjointness.

Verifies before ANY Phase D GRPO training spend:
1. Strict seed disjointness between SFT train (`0..517`), SFT val50 (`2000..2104`),
   RL train (`start_index >= 3000`), `val` (`100000..109999`), and `ood_test` (`200000..209999`).
2. Exact trainer (`prime-rl@ae84c92`, `compile="None"`) vs. `vLLM==0.35.0` (`enable_lora=True`)
   vs. `vLLM==0.35.0` serving merged `sft_step160_bf16` per-token logprob parity on **assistant
   tokens** using the REAL trained `step_160` LoRA adapter on base `Qwen/Qwen3.5-9B`:
   - **Base (no LoRA):** Trainer base vs. vLLM base.
   - **Ablation A (DeltaNet-only real `step_160`):** Keeps real `step_160` LoRA weights ONLY on
     Qwen3.5's 5 Gated DeltaNet projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`,
     `out_proj`), zeroing the other 7 module types. Reports trainer shift vs. base, vLLM shift vs.
     base, `mean_abs_logp_diff`, `p99_abs_logp_diff`, `max_abs_logp_diff`, and `KL(vLLM || trainer)`.
   - **Ablation B (All-12 real `step_160`):** Full trained `step_160` adapter (248 modules)
     comparing trainer vs. `vLLM enable_lora` AND trainer vs. `vLLM` serving merged `sft_step160_bf16`
     AND `vLLM enable_lora` vs. `vLLM` merged.

Confirmed `prime-rl@ae84c92` RL weight-sync behavior:
- `RLConfig.weight_broadcast` defaults to `filesystem` when `trainer.model.lora` is set
  (`packages/prime-rl-configs/src/prime_rl/configs/entrypoints/rl.py:618-621`).
- With default `lora.merge_for_inference = False`, `RLConfig.resolved_inference()` enables
  `vllm.enable_lora = True` (`rl.py:384-386`), `FileSystemWeightSender` writes PEFT
  `adapter_model.safetensors` + `adapter_config.json` (`sender/filesystem.py:33-50`), and
  `FileSystemWeightReceiver` hot-swaps the adapter via `load_lora_adapter()` (`receiver/filesystem.py:29-30`).
- With `lora.merge_for_inference = True` (or `weight_broadcast.type = "nccl"`), weights are merged
  via `policy_state_dict(model)` and broadcast as full weights (`vllm.enable_lora = False`).

Pure-Python helpers (`compute_logprob_parity_stats`, `assert_sft_rl_seed_disjointness`,
`summarize_group_variance`) are unit-tested locally on CPU without torch or vLLM.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DELTANET_LORA_MODULES: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
)
ALL_QWEN35_LORA_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    *DELTANET_LORA_MODULES,
)

# Matching prime-rl@ae84c92 tests/unit/train/models/test_vllm_parity.py `qwen3_5` tolerances
DEFAULT_MAX_ABS_TOL = 0.12
DEFAULT_MISMATCH_KL_TOL = 2e-4
DEFAULT_MIN_ADAPTER_SHIFT = 1e-4

# Known SFT seed ranges (verified against scripts/export_stage3_sft_qwen35.py manifests)
SFT_TRAIN_MAX_SEED = 517
SFT_VAL50_SEED_MIN = 2000
SFT_VAL50_SEED_MAX = 2104
DEFAULT_RL_START_SEED = 3000

PRIME_RL_WEIGHT_SYNC_SUMMARY: dict[str, Any] = {
    "commit": "ae84c92",
    "default_with_lora_merge_false": {
        "transport": "filesystem",
        "vllm_enable_lora": True,
        "sender": "FileSystemWeightSender (PEFT adapter_model.safetensors + adapter_config.json)",
        "receiver": "FileSystemWeightReceiver -> load_lora_adapter() live hot-swap",
        "code_refs": [
            "packages/prime-rl-configs/src/prime_rl/configs/entrypoints/rl.py:384-386,618-621",
            "src/prime_rl/transports/weights/sender/__init__.py:25-27",
            "src/prime_rl/transports/weights/sender/filesystem.py:33-50",
            "src/prime_rl/transports/weights/receiver/filesystem.py:29-30",
        ],
    },
    "with_merge_for_inference_true_or_nccl": {
        "transport": "filesystem (merged full weights) or nccl (merged full weights)",
        "vllm_enable_lora": False,
        "sender": "policy_state_dict(model) merges LoRA into full weights before broadcast",
        "code_refs": [
            "src/prime_rl/trainer/lora.py:202-215",
            "src/prime_rl/transports/weights/sender/filesystem.py:51-55",
            "src/prime_rl/transports/weights/sender/nccl.py:13",
        ],
    },
}


def assert_sft_rl_seed_disjointness(
    *,
    sft_train_seeds: Sequence[int],
    sft_val_seeds: Sequence[int],
    rl_train_seeds: Sequence[int],
    val_seeds: Sequence[int] = range(100_000, 110_000),
    ood_seeds: Sequence[int] = range(200_000, 210_000),
) -> dict[str, Any]:
    """Assert strict pairwise disjointness across SFT train, SFT val50, RL train, val, and ood_test."""
    s_sft_tr = {int(s) for s in sft_train_seeds}
    s_sft_va = {int(s) for s in sft_val_seeds}
    s_rl = {int(s) for s in rl_train_seeds}
    s_val = {int(s) for s in val_seeds}
    s_ood = {int(s) for s in ood_seeds}

    pairs = [
        ("sft_train", s_sft_tr, "sft_val50", s_sft_va),
        ("sft_train", s_sft_tr, "rl_train", s_rl),
        ("sft_val50", s_sft_va, "rl_train", s_rl),
        ("rl_train", s_rl, "val", s_val),
        ("rl_train", s_rl, "ood_test", s_ood),
    ]
    for name_a, set_a, name_b, set_b in pairs:
        overlap = sorted(set_a & set_b)
        if overlap:
            raise ValueError(
                f"Seed leakage between {name_a} and {name_b}: "
                f"{len(overlap)} overlapping seeds (sample={overlap[:10]})."
            )

    return {
        "disjoint": True,
        "sft_train_count": len(s_sft_tr),
        "sft_train_range": [min(s_sft_tr), max(s_sft_tr)] if s_sft_tr else None,
        "sft_val50_count": len(s_sft_va),
        "sft_val50_range": [min(s_sft_va), max(s_sft_va)] if s_sft_va else None,
        "rl_train_count": len(s_rl),
        "rl_train_range": [min(s_rl), max(s_rl)] if s_rl else None,
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Nearest-rank linear-interpolated percentile for q in [0, 1]."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _abs_diff_summary(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    if len(a) != len(b) or not a:
        raise ValueError(f"Sequence length mismatch or empty: {len(a)} vs {len(b)}")
    diffs = sorted(abs(float(x) - float(y)) for x, y in zip(a, b, strict=True))
    return {
        "mean_abs": round(sum(diffs) / len(diffs), 6),
        "p99_abs": round(_percentile(diffs, 0.99), 6),
        "max_abs": round(diffs[-1], 6),
    }


def compute_logprob_parity_stats(
    trainer_logprobs: Sequence[float],
    vllm_logprobs: Sequence[float],
    *,
    trainer_base_logprobs: Sequence[float] | None = None,
    vllm_base_logprobs: Sequence[float] | None = None,
    token_mask: Sequence[bool] | None = None,
    max_abs_tol: float = DEFAULT_MAX_ABS_TOL,
    mismatch_kl_tol: float = DEFAULT_MISMATCH_KL_TOL,
    min_adapter_shift: float = DEFAULT_MIN_ADAPTER_SHIFT,
) -> dict[str, Any]:
    """Compute per-token |Δlogp| (mean, p99, max), `KL(vLLM || trainer)`, and base shifts.

    Using Schulman's non-negative k3 estimator matching `prime-rl@ae84c92` (`test_vllm_parity.py:987-989`):
        log_ratio = trainer_lp - vllm_lp = log(p_trainer / p_vllm)
        KL(vLLM || trainer) = E[exp(log_ratio) - log_ratio - 1]
    When `token_mask` is supplied (e.g. assistant tokens from `Qwen35Renderer.loss_mask`),
    every statistic is computed strictly over masked tokens (`mask[i] is True`).
    """
    if len(trainer_logprobs) != len(vllm_logprobs) or not trainer_logprobs:
        raise ValueError(
            f"Logprob length mismatch or empty: trainer={len(trainer_logprobs)}, vllm={len(vllm_logprobs)}"
        )

    if token_mask is not None:
        if len(token_mask) != len(trainer_logprobs):
            raise ValueError(
                f"token_mask length mismatch: mask={len(token_mask)}, logprobs={len(trainer_logprobs)}"
            )
        indices = [i for i, keep in enumerate(token_mask) if keep]
        if not indices:
            raise ValueError("token_mask selected 0 tokens.")
    else:
        indices = list(range(len(trainer_logprobs)))

    tr_sel = [float(trainer_logprobs[i]) for i in indices]
    vl_sel = [float(vllm_logprobs[i]) for i in indices]

    abs_diffs_sorted: list[float] = []
    kls: list[float] = []
    for lp_t, lp_v in zip(tr_sel, vl_sel, strict=True):
        diff = lp_t - lp_v
        abs_diffs_sorted.append(abs(diff))
        clamped = max(-20.0, min(20.0, diff))
        kls.append(math.expm1(clamped) - diff)
    abs_diffs_sorted.sort()

    mean_abs = sum(abs_diffs_sorted) / len(abs_diffs_sorted)
    p99_abs = _percentile(abs_diffs_sorted, 0.99)
    max_abs = abs_diffs_sorted[-1]
    kl_vllm_to_trainer = sum(kls) / len(kls)

    trainer_shift: dict[str, float] | None = None
    if trainer_base_logprobs is not None:
        if len(trainer_base_logprobs) != len(trainer_logprobs):
            raise ValueError("trainer_base_logprobs length mismatch vs trainer_logprobs")
        tr_base_sel = [float(trainer_base_logprobs[i]) for i in indices]
        trainer_shift = _abs_diff_summary(tr_sel, tr_base_sel)

    vllm_shift: dict[str, float] | None = None
    adapter_active_ok = True
    if vllm_base_logprobs is not None:
        if len(vllm_base_logprobs) != len(vllm_logprobs):
            raise ValueError("vllm_base_logprobs length mismatch vs vllm_logprobs")
        vl_base_sel = [float(vllm_base_logprobs[i]) for i in indices]
        vllm_shift = _abs_diff_summary(vl_sel, vl_base_sel)
        adapter_active_ok = vllm_shift["max_abs"] >= float(min_adapter_shift)
        if trainer_shift is not None:
            adapter_active_ok = adapter_active_ok and (trainer_shift["max_abs"] >= float(min_adapter_shift))

    passed = (
        max_abs <= float(max_abs_tol)
        and kl_vllm_to_trainer <= float(mismatch_kl_tol)
        and adapter_active_ok
    )
    return {
        "tokens_compared": len(indices),
        "mean_abs_logp_diff": round(mean_abs, 6),
        "p99_abs_logp_diff": round(p99_abs, 6),
        "max_abs_logp_diff": round(max_abs, 6),
        "kl_vllm_to_trainer": round(kl_vllm_to_trainer, 8),
        "max_abs_tol": float(max_abs_tol),
        "mismatch_kl_tol": float(mismatch_kl_tol),
        "trainer_shift_vs_base": trainer_shift,
        "vllm_shift_vs_base": vllm_shift,
        "adapter_active_ok": adapter_active_ok,
        "passed": passed,
    }


def summarize_group_variance(scenarios: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute pass/k histograms and non-flat group rates (GRPO sizing stats) from eval rows."""
    by_seed: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(scenarios):
        seed_val = row.get("seed")
        if seed_val is None:
            # Fallback to deterministic index if fixture omits numeric seed
            seed_val = idx
        by_seed[int(seed_val)].append(row)

    def _bucket_stats(seed_items: list[tuple[int, list[Mapping[str, Any]]]]) -> dict[str, Any]:
        hist: Counter[int] = Counter()
        non_flat = 0
        zero_pass_flat = 0
        zero_pass_non_flat = 0
        mixed_pass = 0
        all_pass = 0
        for _s, rows in seed_items:
            k = len(rows)
            k_pass = sum(1 for r in rows if bool(r["verification"]["passed"]))
            hist[k_pass] += 1
            rews = [float(r["verification"]["reward"]) for r in rows]
            r_span = max(rews) - min(rews) if rews else 0.0
            is_non_flat = r_span > 1e-6
            if is_non_flat:
                non_flat += 1
            if k_pass == 0:
                if is_non_flat:
                    zero_pass_non_flat += 1
                else:
                    zero_pass_flat += 1
            elif k_pass == k:
                all_pass += 1
            else:
                mixed_pass += 1
        n_seeds = len(seed_items)
        return {
            "seed_count": n_seeds,
            "pass_histogram": {str(k): int(v) for k, v in sorted(hist.items())},
            "non_flat_groups": non_flat,
            "non_flat_group_rate": round(non_flat / n_seeds, 4) if n_seeds else 0.0,
            "mixed_pass_groups": mixed_pass,
            "mixed_pass_rate": round(mixed_pass / n_seeds, 4) if n_seeds else 0.0,
            "zero_pass_flat_groups": zero_pass_flat,
            "zero_pass_non_flat_groups": zero_pass_non_flat,
            "all_pass_groups": all_pass,
        }

    all_items = sorted(by_seed.items())
    real_items = [(s, rows) for s, rows in all_items if not bool(rows[0].get("is_compliant_decoy", False))]
    decoy_items = [(s, rows) for s, rows in all_items if bool(rows[0].get("is_compliant_decoy", False))]
    return {
        "overall": _bucket_stats(all_items),
        "real_violation": _bucket_stats(real_items),
        "decoy": _bucket_stats(decoy_items),
    }


def _render_val_sequences_with_assistant_masks(
    *,
    base_model: str,
    val_jsonl: Path,
    num_val_rows: int,
    max_tokens: int,
) -> tuple[list[str], list[list[int]], list[list[bool]]]:
    """Render held-out SFT validation rows via prime-rl's exact Qwen35RendererConfig to get assistant masks."""
    import merge_and_verify_lora as mvl
    from renderers import Qwen35RendererConfig
    from renderers.base import build_training_sample, create_renderer
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model)
    renderer = create_renderer(tok, Qwen35RendererConfig(enable_thinking=True))

    raw_rows = [json.loads(ln) for ln in val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scenario_ids: list[str] = []
    token_seqs: list[list[int]] = []
    assistant_masks: list[list[bool]] = []

    for row in raw_rows:
        if len(token_seqs) >= num_val_rows:
            break
        msgs = [mvl._drop_null_fields(m) for m in row["messages"]]
        tools = [mvl._drop_null_fields(t) for t in row.get("tools") or []]
        sample = build_training_sample(renderer, msgs, tools=tools, ensure_final_stop=True)
        input_ids = [int(x) for x in sample.token_ids]
        loss_mask = [bool(x) for x in sample.loss_mask]
        if len(input_ids) > max_tokens:
            input_ids = input_ids[:max_tokens]
            loss_mask = loss_mask[:max_tokens]
        # Shift mask by 1 to align with next-token logprobs at positions 1..L-1
        shifted_mask = loss_mask[1:]
        if sum(shifted_mask) < 50:
            continue
        scenario_ids.append(str(row.get("scenario_id", f"row_{len(token_seqs)}")))
        token_seqs.append(input_ids)
        assistant_masks.append(shifted_mask)

    if not token_seqs:
        raise RuntimeError(f"No validation rows with >=50 assistant tokens found in {val_jsonl}")
    return scenario_ids, token_seqs, assistant_masks


def _load_real_step160_lora_from_dcp(ckpt_dir: Path) -> tuple[dict[str, tuple[Any, Any]], float]:
    """Load real trained (lora_A, lora_B) tensors from a prime-rl DCP checkpoint (`step_160/trainer`)."""
    import merge_and_verify_lora as mvl

    _, trainer_dir = mvl._resolve_dcp_dir(ckpt_dir)
    mapping_path = trainer_dir / "mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Missing mapping.json in {trainer_dir}")

    prefix, tensors_map = mvl.parse_prime_mapping(mapping_path)
    lora_entries, _, _ = mvl.classify_mapping_entries(tensors_map)
    if not lora_entries:
        raise RuntimeError(f"No LoRA entries found in {mapping_path}")

    needed_dcp_keys: set[str] = set()
    for entry in lora_entries.values():
        needed_dcp_keys.add(f"{prefix}{entry['lora_a']['from']}")
        needed_dcp_keys.add(f"{prefix}{entry['lora_b']['from']}")

    state_dict = mvl._read_dcp_tensors(trainer_dir, sorted(needed_dcp_keys))

    module_ab: dict[str, tuple[Any, Any]] = {}
    scales: set[float] = set()
    for hf_weight_key, entry in lora_entries.items():
        if not hf_weight_key.endswith(".weight"):
            raise ValueError(f"Unexpected LoRA mapping key (no .weight suffix): {hf_weight_key}")
        mod_fqn = hf_weight_key[: -len(".weight")]
        a_t = mvl._extract_view(state_dict[f"{prefix}{entry['lora_a']['from']}"], entry["lora_a"].get("index") or [])
        b_t = mvl._extract_view(state_dict[f"{prefix}{entry['lora_b']['from']}"], entry["lora_b"].get("index") or [])
        module_ab[mod_fqn] = (a_t, b_t)
        scales.add(float(entry["scale"]))

    if len(scales) != 1:
        raise RuntimeError(f"Inconsistent LoRA scales in {mapping_path}: {scales}")
    return module_ab, next(iter(scales))


def _run_trainer_side(
    *,
    base_model: str,
    ckpt_dir: Path,
    token_seqs: list[list[int]],
    adapter_out_root: Path,
) -> dict[str, Any]:
    """Run prime-rl trainer forward (compile=None) on base Qwen3.5-9B with real step_160 LoRA."""
    import torch
    from huggingface_hub import snapshot_download
    from prime_rl.configs.components.trainer.model import LoRAConfig, TrainerModelConfig
    from prime_rl.trainer.lora import apply_lora_to_model, get_lora_state, save_lora_config
    from prime_rl.trainer.model import (
        forward,
        get_fp32_modules,
        get_model,
        resolve_auto_attn,
    )
    from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
    from prime_rl.utils.weights import load_state_dict, save_state_dict

    real_ab, scale = _load_real_step160_lora_from_dcp(ckpt_dir)
    sample_a = next(iter(real_ab.values()))[0]
    rank = int(sample_a.shape[0])
    alpha = float(scale * rank)

    # Resolve local base model directory (either already local or HF hub snapshot)
    base_path = Path(base_model)
    if not base_path.is_dir():
        base_path = Path(snapshot_download(repo_id=base_model, repo_type="model"))

    cfg = TrainerModelConfig(
        name=str(base_path),
        compile=None,
        ac=None,
        lora=LoRAConfig(
            rank=rank,
            alpha=alpha,
            dropout=0.0,
            target_modules=list(ALL_QWEN35_LORA_MODULES),
            merge_for_inference=False,
        ),
    )
    resolve_auto_attn(cfg)
    model = get_model(cfg, dtype=torch.bfloat16)
    lm_head_chunk_size = (
        cfg.fused_lm_head_token_chunk_size if isinstance(cfg.fused_lm_head_token_chunk_size, int) else None
    )
    inject_prime_lm_head(model, chunk_size=lm_head_chunk_size)
    for mod in get_fp32_modules(model):
        mod.to(torch.float32)

    model.to_empty(device="cuda")
    model.tie_weights()
    model.init_buffers_post_meta()

    # Load base HF weights (dropping mtp.* keys as prime-rl's Qwen3.5 conversion_chain does)
    loaded_sd = {k: v for k, v in load_state_dict(base_path).items() if not k.startswith("mtp.")}
    model_sd = model.state_dict()
    if getattr(model.config, "tie_word_embeddings", False):
        model_sd.pop("lm_head.weight", None)
    missing = sorted(set(model_sd.keys()) - set(loaded_sd.keys()))
    unexpected = sorted(set(loaded_sd.keys()) - set(model_sd.keys()))
    if missing or unexpected:
        raise RuntimeError(
            f"Base state dict mismatch loading {base_path}: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    with torch.no_grad():
        for key, target_tensor in model_sd.items():
            target_tensor.copy_(loaded_sd[key].to(device=target_tensor.device, dtype=target_tensor.dtype))
    del loaded_sd

    assert cfg.lora is not None
    apply_lora_to_model(model, cfg.lora)
    model.eval()

    adapted_names: list[str] = []
    deltanet_names: list[str] = []
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            adapted_names.append(name)
            if name.split(".")[-1] in DELTANET_LORA_MODULES:
                deltanet_names.append(name)

    if set(adapted_names) != set(real_ab.keys()):
        only_model = sorted(set(adapted_names) - set(real_ab.keys()))
        only_ckpt = sorted(set(real_ab.keys()) - set(adapted_names))
        raise RuntimeError(
            f"Real step_160 LoRA module mismatch: only_in_model={only_model[:5]}, only_in_ckpt={only_ckpt[:5]}"
        )

    # Measure real trained ΔW RMS stats for reporting
    dw_rms_vals: list[float] = []
    dn_dw_rms_vals: list[float] = []
    for mod_name, (a_t, b_t) in real_ab.items():
        dw = (scale * (b_t.float() @ a_t.float()))
        rms = float(dw.pow(2).mean().sqrt().item())
        dw_rms_vals.append(rms)
        if mod_name.split(".")[-1] in DELTANET_LORA_MODULES:
            dn_dw_rms_vals.append(rms)

    def _compute_logprobs(mdl: Any) -> list[list[float]]:
        out_lps: list[list[float]] = []
        with torch.no_grad():
            for seq in token_seqs:
                seq_len = len(seq)
                input_ids = torch.tensor([seq], dtype=torch.long, device="cuda")
                pos_ids = torch.arange(seq_len, dtype=torch.long, device="cuda").unsqueeze(0)
                labels = torch.tensor([seq[1:] + [0]], dtype=torch.long, device="cuda")
                out = forward(
                    mdl,
                    input_ids,
                    pos_ids,
                    seq_lens=torch.tensor([seq_len], dtype=torch.long),
                    labels=labels,
                    temperature=torch.ones_like(input_ids, dtype=torch.float32),
                )
                row_lps = out["logprobs"][0, :-1].float().cpu().tolist()
                out_lps.append([float(x) for x in row_lps])
        return out_lps

    def _export_adapter(mdl: Any, subdir: Path) -> dict[str, Any]:
        subdir.mkdir(parents=True, exist_ok=True)
        sd = get_lora_state().adapter_state_dict()
        cpu_sd = {k: v.detach().to("cpu", non_blocking=False).contiguous() for k, v in sd.items()}
        save_state_dict(cpu_sd, subdir, save_sharded=False, adapter=True)
        save_lora_config(mdl, subdir, rank=rank, alpha=alpha, dropout=0.0)
        return {
            "adapter_dir": str(subdir),
            "tensor_count": len(cpu_sd),
            "deltanet_tensor_count": sum(
                1 for k in cpu_sd if any(f".{m}." in k for m in DELTANET_LORA_MODULES)
            ),
            "sample_deltanet_keys": sorted(
                k for k in cpu_sd if any(f".{m}." in k for m in DELTANET_LORA_MODULES)
            )[:10],
        }

    # 0. Base (lora_B = 0 -> exact base Qwen3.5-9B)
    base_lps = _compute_logprobs(model)

    # 1. Ablation A: Real step_160 DeltaNet-only LoRA (in_proj_qkv/z/a/b + out_proj ONLY)
    with torch.no_grad():
        for name, mod in model.named_modules():
            if name in real_ab:
                a_t, b_t = real_ab[name]
                if name.split(".")[-1] in DELTANET_LORA_MODULES:
                    mod.lora_A.copy_(a_t.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                    mod.lora_B.copy_(b_t.to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                else:
                    mod.lora_A.zero_()
                    mod.lora_B.zero_()
    deltanet_lps = _compute_logprobs(model)
    deltanet_meta = _export_adapter(model, adapter_out_root / "adapter_step160_deltanet_only")

    # 2. Ablation B: Real step_160 All-12 target_modules
    with torch.no_grad():
        for name, mod in model.named_modules():
            if name in real_ab:
                a_t, b_t = real_ab[name]
                mod.lora_A.copy_(a_t.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(b_t.to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
    all12_lps = _compute_logprobs(model)
    all12_meta = _export_adapter(model, adapter_out_root / "adapter_step160_all12")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "ckpt_dir": str(ckpt_dir),
        "rank": rank,
        "alpha": alpha,
        "scale": scale,
        "adapted_module_count": len(adapted_names),
        "deltanet_module_count": len(deltanet_names),
        "delta_w_rms_mean_all12": round(sum(dw_rms_vals) / len(dw_rms_vals), 7),
        "delta_w_rms_mean_deltanet": round(sum(dn_dw_rms_vals) / len(dn_dw_rms_vals), 7),
        "base_logprobs": base_lps,
        "deltanet_only": {"logprobs": deltanet_lps, **deltanet_meta},
        "all12": {"logprobs": all12_lps, **all12_meta},
    }


def _extract_vllm_prompt_logprobs(outputs: list[Any], seqs: list[list[int]]) -> list[list[float]]:
    res: list[list[float]] = []
    for out, seq in zip(outputs, seqs, strict=True):
        plp = out.prompt_logprobs
        assert plp is not None and len(plp) == len(seq)
        row_lps: list[float] = []
        for pos in range(1, len(seq)):
            tok_id = seq[pos]
            entry = plp[pos]
            assert entry is not None and tok_id in entry
            row_lps.append(float(entry[tok_id].logprob))
        res.append(row_lps)
    return res


def _run_vllm_lora_side(
    *,
    base_model: str,
    token_seqs: list[list[int]],
    deltanet_adapter_dir: str,
    all12_adapter_dir: str,
    rank: int,
    max_model_len: int,
) -> dict[str, list[list[float]]]:
    """Load base Qwen3.5-9B + real step_160 PEFT LoRA adapters in vLLM and extract prompt_logprobs."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=base_model,
        dtype="bfloat16",
        max_model_len=max_model_len,
        enable_lora=True,
        max_lora_rank=rank,
        max_loras=2,
        enforce_eager=True,
        gpu_memory_utilization=0.80,
    )
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0, detokenize=False)

    def _score_all(engine: Any, lora_req: Any = None) -> list[list[float]]:
        out_rows: list[list[float]] = []
        for seq in token_seqs:
            outs = engine.generate(
                [TokensPrompt(prompt_token_ids=seq)],
                sp,
                lora_request=lora_req,
                use_tqdm=False,
            )
            out_rows.extend(_extract_vllm_prompt_logprobs(outs, [seq]))
        return out_rows

    try:
        vllm_base = _score_all(llm, None)
        vllm_dn = _score_all(llm, LoRARequest("step160_deltanet_only", 1, deltanet_adapter_dir))
        vllm_all12 = _score_all(llm, LoRARequest("step160_all12", 2, all12_adapter_dir))
    finally:
        engine_core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
        if engine_core is not None and hasattr(engine_core, "shutdown"):
            engine_core.shutdown()
        del llm
        gc.collect()
    return {
        "base": vllm_base,
        "deltanet_only": vllm_dn,
        "all12": vllm_all12,
    }


def _run_vllm_merged_side(
    *,
    merged_model_dir: str,
    token_seqs: list[list[int]],
    max_model_len: int,
) -> list[list[float]]:
    """Load merged BF16 sft_step160_bf16 in vLLM (no LoRA) and extract prompt_logprobs."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=merged_model_dir,
        dtype="bfloat16",
        max_model_len=max_model_len,
        enable_lora=False,
        enforce_eager=True,
        gpu_memory_utilization=0.80,
    )
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0, detokenize=False)
    try:
        out_rows: list[list[float]] = []
        for seq in token_seqs:
            outs = llm.generate([TokensPrompt(prompt_token_ids=seq)], sp, use_tqdm=False)
            out_rows.extend(_extract_vllm_prompt_logprobs(outs, [seq]))
        return out_rows
    finally:
        engine_core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
        if engine_core is not None and hasattr(engine_core, "shutdown"):
            engine_core.shutdown()
        del llm
        gc.collect()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase D Pre-Flight: Real step_160 trainer vs. vLLM LoRA vs. vLLM merged logprob parity."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser(
        "trainer-export",
        help="Run prime-rl trainer forward with real step_160 DCP LoRA & export PEFT adapters (prime-rl venv).",
    )
    p_tr.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    p_tr.add_argument("--ckpt-dir", type=Path, required=True)
    p_tr.add_argument("--val-jsonl", type=Path, required=True)
    p_tr.add_argument("--work-dir", type=Path, required=True)
    p_tr.add_argument("--num-val-rows", type=int, default=4)
    p_tr.add_argument("--max-tokens", type=int, default=32768)

    p_vl = sub.add_parser(
        "vllm-score-lora",
        help="Score base + real step_160 PEFT LoRA adapters in vLLM (vllm venv, separate GPU process).",
    )
    p_vl.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    p_vl.add_argument("--work-dir", type=Path, required=True)
    p_vl.add_argument("--max-model-len", type=int, default=32768)

    p_vm = sub.add_parser(
        "vllm-score-merged",
        help="Score merged sft_step160_bf16 in vLLM & emit complete assistant-token parity JSON (vllm venv).",
    )
    p_vm.add_argument("--merged-model-dir", required=True)
    p_vm.add_argument("--work-dir", type=Path, required=True)
    p_vm.add_argument("--out-json", type=Path, required=True)
    p_vm.add_argument("--max-model-len", type=int, default=32768)
    p_vm.add_argument("--max-abs-tol", type=float, default=DEFAULT_MAX_ABS_TOL)
    p_vm.add_argument("--mismatch-kl-tol", type=float, default=DEFAULT_MISMATCH_KL_TOL)

    args = parser.parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    trainer_cache = args.work_dir / "trainer_logprobs.json"
    vllm_lora_cache = args.work_dir / "vllm_lora_logprobs.json"

    if args.cmd == "trainer-export":
        sids, token_seqs, assistant_masks = _render_val_sequences_with_assistant_masks(
            base_model=args.base_model,
            val_jsonl=args.val_jsonl,
            num_val_rows=args.num_val_rows,
            max_tokens=args.max_tokens,
        )
        trainer_res = _run_trainer_side(
            base_model=args.base_model,
            ckpt_dir=args.ckpt_dir,
            token_seqs=token_seqs,
            adapter_out_root=args.work_dir,
        )
        total_asst = sum(sum(m) for m in assistant_masks)
        total_toks = sum(len(m) for m in assistant_masks)
        payload = {
            "base_model": args.base_model,
            "val_jsonl": str(args.val_jsonl),
            "scenario_ids": sids,
            "token_seqs": token_seqs,
            "assistant_masks": assistant_masks,
            "total_tokens": total_toks,
            "assistant_tokens": total_asst,
            "trainer": trainer_res,
        }
        trainer_cache.write_text(json.dumps(payload), encoding="utf-8")
        print(
            f"Exported real step_160 trainer logprobs + PEFT adapters "
            f"({trainer_res['adapted_module_count']} modules, {trainer_res['deltanet_module_count']} DeltaNet, "
            f"deltaW_rms_all12={trainer_res['delta_w_rms_mean_all12']}, "
            f"deltaW_rms_dn={trainer_res['delta_w_rms_mean_deltanet']}, "
            f"rows={len(sids)}, assistant_tokens={total_asst}/{total_toks}) -> {trainer_cache}"
        )
        return 0

    if args.cmd == "vllm-score-lora":
        cached = json.loads(trainer_cache.read_text(encoding="utf-8"))
        tr = cached["trainer"]
        vl = _run_vllm_lora_side(
            base_model=args.base_model,
            token_seqs=cached["token_seqs"],
            deltanet_adapter_dir=tr["deltanet_only"]["adapter_dir"],
            all12_adapter_dir=tr["all12"]["adapter_dir"],
            rank=int(tr["rank"]),
            max_model_len=args.max_model_len,
        )
        vllm_lora_cache.write_text(json.dumps(vl), encoding="utf-8")
        print(f"Saved vLLM base + real step_160 LoRA logprobs -> {vllm_lora_cache}")
        return 0

    if args.cmd == "vllm-score-merged":
        cached = json.loads(trainer_cache.read_text(encoding="utf-8"))
        vl = json.loads(vllm_lora_cache.read_text(encoding="utf-8")) if vllm_lora_cache.is_file() else None
        tr = cached["trainer"]
        vl_merged = _run_vllm_merged_side(
            merged_model_dir=args.merged_model_dir,
            token_seqs=cached["token_seqs"],
            max_model_len=args.max_model_len,
        )

        def _flat(nested: list[list[Any]]) -> list[Any]:
            return [x for row in nested for x in row]

        asst_mask = _flat(cached["assistant_masks"])
        tr_base = _flat(tr["base_logprobs"])
        tr_dn = _flat(tr["deltanet_only"]["logprobs"])
        tr_all12 = _flat(tr["all12"]["logprobs"])
        vl_mrg = _flat(vl_merged)
        vl_base = _flat(vl["base"]) if vl is not None else None
        vl_dn = _flat(vl["deltanet_only"]) if vl is not None else None
        vl_all12 = _flat(vl["all12"]) if vl is not None else None

        def _build_suite(mask: list[bool] | None) -> dict[str, Any]:
            suite: dict[str, Any] = {
                "all12_lora_vs_vllm_merged": compute_logprob_parity_stats(
                    tr_all12,
                    vl_mrg,
                    trainer_base_logprobs=tr_base,
                    vllm_base_logprobs=vl_base,
                    token_mask=mask,
                    max_abs_tol=args.max_abs_tol,
                    mismatch_kl_tol=args.mismatch_kl_tol,
                ),
            }
            if vl_base is not None and vl_dn is not None and vl_all12 is not None:
                suite["base_no_lora"] = compute_logprob_parity_stats(
                    tr_base,
                    vl_base,
                    token_mask=mask,
                    max_abs_tol=args.max_abs_tol,
                    mismatch_kl_tol=args.mismatch_kl_tol,
                )
                suite["deltanet_only_lora"] = compute_logprob_parity_stats(
                    tr_dn,
                    vl_dn,
                    trainer_base_logprobs=tr_base,
                    vllm_base_logprobs=vl_base,
                    token_mask=mask,
                    max_abs_tol=args.max_abs_tol,
                    mismatch_kl_tol=args.mismatch_kl_tol,
                )
                suite["all12_lora_vs_vllm_lora"] = compute_logprob_parity_stats(
                    tr_all12,
                    vl_all12,
                    trainer_base_logprobs=tr_base,
                    vllm_base_logprobs=vl_base,
                    token_mask=mask,
                    max_abs_tol=args.max_abs_tol,
                    mismatch_kl_tol=args.mismatch_kl_tol,
                )
                suite["vllm_lora_vs_vllm_merged"] = compute_logprob_parity_stats(
                    vl_mrg,
                    vl_all12,
                    trainer_base_logprobs=vl_base,
                    vllm_base_logprobs=vl_base,
                    token_mask=mask,
                    max_abs_tol=args.max_abs_tol,
                    mismatch_kl_tol=args.mismatch_kl_tol,
                )
            return suite

        asst_suite = _build_suite(asst_mask)
        all_tok_suite = _build_suite(None)
        overall_passed = bool(
            vl is not None
            and asst_suite["base_no_lora"]["passed"]
            and asst_suite["deltanet_only_lora"]["passed"]
            and asst_suite["all12_lora_vs_vllm_lora"]["passed"]
            and asst_suite["all12_lora_vs_vllm_merged"]["passed"]
        )
        report = {
            "base_model": cached["base_model"],
            "merged_model_dir": args.merged_model_dir,
            "ckpt_dir": tr["ckpt_dir"],
            "scenario_ids": cached["scenario_ids"],
            "total_tokens": cached["total_tokens"],
            "assistant_tokens": cached["assistant_tokens"],
            "lora_config": {
                "rank": tr["rank"],
                "alpha": tr["alpha"],
                "scale": tr["scale"],
                "adapted_module_count": tr["adapted_module_count"],
                "deltanet_module_count": tr["deltanet_module_count"],
                "delta_w_rms_mean_all12": tr["delta_w_rms_mean_all12"],
                "delta_w_rms_mean_deltanet": tr["delta_w_rms_mean_deltanet"],
            },
            "weight_sync_mode_prime_rl_ae84c92": PRIME_RL_WEIGHT_SYNC_SUMMARY,
            "deltanet_adapter_meta": {k: v for k, v in tr["deltanet_only"].items() if k != "logprobs"},
            "all12_adapter_meta": {k: v for k, v in tr["all12"].items() if k != "logprobs"},
            "parity_assistant_tokens": asst_suite,
            "parity_all_tokens": all_tok_suite,
            "passed": overall_passed,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if not overall_passed:
            print("WARNING: Real step_160 LoRA logprob parity FAILED gate (see report JSON).", file=sys.stderr)
            return 1
        print("PASS: Real step_160 trainer vs. vLLM LoRA vs. vLLM merged parity PASSED on assistant tokens!")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
