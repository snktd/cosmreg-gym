#!/usr/bin/env python3
"""Phase D Pre-Flight Verification: Trainer vs. vLLM LoRA Logprob Parity + Seed Disjointness.

Verifies before ANY Phase D GRPO training spend:
1. Strict seed disjointness between SFT train (`0..517`), SFT val50 (`2000..2104`),
   RL train (`start_index >= 3000`), `val` (`100000..109999`), and `ood_test` (`200000..209999`).
2. Exact trainer (`prime-rl@ae84c92`, `compile="None"`) vs. inference (`vLLM==0.35.0`,
   `enable_lora=True`) per-token logprob parity when our LoRA adapter is exported in
   `prime-rl`'s exact `FileSystemWeightSender` PEFT format and loaded into vLLM:
   - **Ablation A (DeltaNet-only):** Non-zero LoRA weights ONLY on Qwen3.5's 5 Gated DeltaNet
     projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`), with all
     attention/MLP adapters zeroed. Proves vLLM actually applies DeltaNet LoRA (adapter shifts
     vLLM logprobs materially vs. base) AND matches trainer logprobs within `prime-rl`'s
     `test_vllm_parity.py` tolerances (`max |Δlogp| <= 0.12`, `mismatch_kl <= 2e-4`).
   - **Ablation B (All 12 target_modules):** Non-zero LoRA weights across all 248 decoder linear
     layers (attention + MLP + all 5 Gated DeltaNet projections).

Pure-Python helpers (`compute_logprob_parity_stats`, `assert_sft_rl_seed_disjointness`) are
unit-tested locally on CPU without torch or vLLM.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from collections.abc import Sequence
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
DEFAULT_MIN_ADAPTER_SHIFT = 1e-3

# Known SFT seed ranges (verified against scripts/export_stage3_sft_qwen35.py SHA-256 manifest)
SFT_TRAIN_MAX_SEED = 517
SFT_VAL50_SEED_MIN = 2000
SFT_VAL50_SEED_MAX = 2104
DEFAULT_RL_START_SEED = 3000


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


def compute_logprob_parity_stats(
    trainer_logprobs: Sequence[float],
    vllm_logprobs: Sequence[float],
    *,
    vllm_base_logprobs: Sequence[float] | None = None,
    max_abs_tol: float = DEFAULT_MAX_ABS_TOL,
    mismatch_kl_tol: float = DEFAULT_MISMATCH_KL_TOL,
    min_adapter_shift: float = DEFAULT_MIN_ADAPTER_SHIFT,
) -> dict[str, Any]:
    """Compute per-token |Δlogp| and mismatch KL (`exp(lp_t - lp_v) - (lp_t - lp_v) - 1`).

    Uses the standard non-negative Schulman k3 / prime-rl `mismatch_kl` estimator over sampled/prompt
    tokens: `mean(exp(delta) - delta - 1)` where `delta = trainer_lp - vllm_lp`.
    """
    if len(trainer_logprobs) != len(vllm_logprobs) or not trainer_logprobs:
        raise ValueError(
            f"Logprob length mismatch or empty: trainer={len(trainer_logprobs)}, vllm={len(vllm_logprobs)}"
        )

    abs_diffs: list[float] = []
    kls: list[float] = []
    for lp_t, lp_v in zip(trainer_logprobs, vllm_logprobs, strict=True):
        diff = float(lp_t) - float(lp_v)
        abs_diffs.append(abs(diff))
        # Clamp exponent for numerical stability while remaining exact in normal range
        clamped = max(-20.0, min(20.0, diff))
        kls.append(math.exp(clamped) - diff - 1.0)

    max_abs = max(abs_diffs)
    mean_abs = sum(abs_diffs) / len(abs_diffs)
    mismatch_kl = sum(kls) / len(kls)

    base_shift_max: float | None = None
    base_shift_mean: float | None = None
    adapter_active_ok = True
    if vllm_base_logprobs is not None:
        if len(vllm_base_logprobs) != len(vllm_logprobs):
            raise ValueError("vllm_base_logprobs length mismatch vs vllm_logprobs")
        shifts = [abs(float(a) - float(b)) for a, b in zip(vllm_logprobs, vllm_base_logprobs, strict=True)]
        base_shift_max = max(shifts)
        base_shift_mean = sum(shifts) / len(shifts)
        adapter_active_ok = base_shift_max >= float(min_adapter_shift)

    passed = (
        max_abs <= float(max_abs_tol)
        and mismatch_kl <= float(mismatch_kl_tol)
        and adapter_active_ok
    )
    return {
        "tokens_compared": len(abs_diffs),
        "max_abs_diff": round(max_abs, 6),
        "mean_abs_diff": round(mean_abs, 6),
        "mismatch_kl": round(mismatch_kl, 8),
        "max_abs_tol": float(max_abs_tol),
        "mismatch_kl_tol": float(mismatch_kl_tol),
        "vllm_adapter_vs_base_max_abs": round(base_shift_max, 6) if base_shift_max is not None else None,
        "vllm_adapter_vs_base_mean_abs": round(base_shift_mean, 6) if base_shift_mean is not None else None,
        "adapter_active_ok": adapter_active_ok,
        "passed": passed,
    }


def _build_token_prompts(model_path: str, seeds: Sequence[int], max_tokens: int = 1024) -> list[list[int]]:
    """Build real CosmReg-Gym tokenized prompts using the model's tokenizer."""
    from transformers import AutoTokenizer

    from cosmreg.env import CosmRegEnv
    from cosmreg.generator.engine import CosmRegScenarioGenerator
    from cosmreg.rules.engine import RuleEngine

    tok = AutoTokenizer.from_pretrained(model_path)
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine, default_difficulty="messy_compound", default_split="train")
    token_seqs: list[list[int]] = []
    for seed in seeds:
        sc = gen.generate(seed=int(seed), difficulty="messy_compound", split="train")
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
        rendered = tok.apply_chat_template(
            [
                {"role": "system", "content": obs.system_prompt},
                {"role": "user", "content": obs.user_prompt},
            ],
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
        )
        if not isinstance(rendered, list):
            rendered = list(rendered["input_ids"])
        token_seqs.append([int(x) for x in rendered[:max_tokens]])
    return token_seqs


def _run_trainer_side(
    *,
    model_path: str,
    token_seqs: list[list[int]],
    adapter_out_root: Path,
    rank: int,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    """Run prime-rl trainer forward (compile=None) for base, DeltaNet-only LoRA, and all-12 LoRA,
    exporting both adapters in prime-rl's exact PEFT filesystem broadcast format."""
    import torch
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

    cfg = TrainerModelConfig(
        name=model_path,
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

    # Load exact weights from merged HF directory (zero mtp.* keys; matches prime-rl state_dict 1:1)
    loaded_sd = load_state_dict(Path(model_path))
    model_sd = model.state_dict()
    if getattr(model.config, "tie_word_embeddings", False):
        model_sd.pop("lm_head.weight", None)
    missing = sorted(set(model_sd.keys()) - set(loaded_sd.keys()))
    unexpected = sorted(set(loaded_sd.keys()) - set(model_sd.keys()))
    if missing or unexpected:
        raise RuntimeError(
            f"State dict key mismatch loading {model_path}: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    with torch.no_grad():
        for key, target_tensor in model_sd.items():
            target_tensor.copy_(loaded_sd[key].to(device=target_tensor.device, dtype=target_tensor.dtype))
    del loaded_sd

    # Apply LoRA AFTER loading base weights so LoRALinear initializes lora_A/lora_B on cuda in bf16
    assert cfg.lora is not None
    apply_lora_to_model(model, cfg.lora)
    model.eval()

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

    # 0. Base (zero B -> exact zero LoRA contribution)
    base_lps = _compute_logprobs(model)

    # Deterministic seeded non-zero A and B on all LoRA modules
    gen = torch.Generator(device="cuda").manual_seed(seed)
    saved_ab: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    adapted_names: list[str] = []
    deltanet_names: list[str] = []
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            adapted_names.append(name)
            a_val = torch.randn(mod.lora_A.shape, generator=gen, device="cuda", dtype=mod.lora_A.dtype) * 0.02
            b_val = torch.randn(mod.lora_B.shape, generator=gen, device="cuda", dtype=mod.lora_B.dtype) * 0.01
            saved_ab[name] = (a_val.clone(), b_val.clone())
            if name.split(".")[-1] in DELTANET_LORA_MODULES:
                deltanet_names.append(name)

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

    # 1. Ablation A: DeltaNet-only LoRA (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj ONLY)
    with torch.no_grad():
        for name, mod in model.named_modules():
            if name in saved_ab:
                a_val, b_val = saved_ab[name]
                if name.split(".")[-1] in DELTANET_LORA_MODULES:
                    mod.lora_A.copy_(a_val)
                    mod.lora_B.copy_(b_val)
                else:
                    mod.lora_A.zero_()
                    mod.lora_B.zero_()
    deltanet_lps = _compute_logprobs(model)
    deltanet_meta = _export_adapter(model, adapter_out_root / "adapter_deltanet_only")

    # 2. Ablation B: All 12 target_modules active
    with torch.no_grad():
        for name, mod in model.named_modules():
            if name in saved_ab:
                a_val, b_val = saved_ab[name]
                mod.lora_A.copy_(a_val)
                mod.lora_B.copy_(b_val)
    all12_lps = _compute_logprobs(model)
    all12_meta = _export_adapter(model, adapter_out_root / "adapter_all12")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "adapted_module_count": len(adapted_names),
        "deltanet_module_count": len(deltanet_names),
        "base_logprobs": base_lps,
        "deltanet_only": {"logprobs": deltanet_lps, **deltanet_meta},
        "all12": {"logprobs": all12_lps, **all12_meta},
    }


def _run_vllm_side(
    *,
    model_path: str,
    token_seqs: list[list[int]],
    deltanet_adapter_dir: str,
    all12_adapter_dir: str,
    rank: int,
) -> dict[str, list[list[float]]]:
    """Load merged model + PEFT LoRA adapters in vLLM and extract per-token prompt_logprobs."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=8192,
        enable_lora=True,
        max_lora_rank=rank,
        max_loras=2,
        enforce_eager=True,
        gpu_memory_utilization=0.75,
    )
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
    prompts = [TokensPrompt(prompt_token_ids=seq) for seq in token_seqs]

    def _extract(outputs: list[Any], seqs: list[list[int]]) -> list[list[float]]:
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

    try:
        vllm_base = _extract(llm.generate(prompts, sp, use_tqdm=False), token_seqs)
        vllm_dn = _extract(
            llm.generate(
                prompts,
                sp,
                lora_request=LoRARequest("deltanet_only", 1, deltanet_adapter_dir),
                use_tqdm=False,
            ),
            token_seqs,
        )
        vllm_all12 = _extract(
            llm.generate(
                prompts,
                sp,
                lora_request=LoRARequest("all12", 2, all12_adapter_dir),
                use_tqdm=False,
            ),
            token_seqs,
        )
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase D trainer vs. vLLM LoRA logprob parity check.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("trainer-export", help="Run prime-rl trainer forward & export PEFT adapters (run in prime-rl venv).")
    p_tr.add_argument("--model-path", required=True)
    p_tr.add_argument("--work-dir", type=Path, required=True)
    p_tr.add_argument("--seeds", type=int, nargs="+", default=[3000, 3001])
    p_tr.add_argument("--max-tokens", type=int, default=1024)
    p_tr.add_argument("--rank", type=int, default=32)
    p_tr.add_argument("--alpha", type=float, default=64.0)

    p_vl = sub.add_parser("vllm-compare", help="Load exported PEFT adapters in vLLM & compare logprobs (run in vllm venv).")
    p_vl.add_argument("--model-path", required=True)
    p_vl.add_argument("--work-dir", type=Path, required=True)
    p_vl.add_argument("--out-json", type=Path, required=True)
    p_vl.add_argument("--rank", type=int, default=32)
    p_vl.add_argument("--max-abs-tol", type=float, default=DEFAULT_MAX_ABS_TOL)
    p_vl.add_argument("--mismatch-kl-tol", type=float, default=DEFAULT_MISMATCH_KL_TOL)

    args = parser.parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.work_dir / "trainer_logprobs.json"

    if args.cmd == "trainer-export":
        token_seqs = _build_token_prompts(args.model_path, args.seeds, max_tokens=args.max_tokens)
        trainer_res = _run_trainer_side(
            model_path=args.model_path,
            token_seqs=token_seqs,
            adapter_out_root=args.work_dir,
            rank=args.rank,
            alpha=args.alpha,
            seed=42,
        )
        payload = {
            "model_path": args.model_path,
            "seeds": list(args.seeds),
            "token_seqs": token_seqs,
            "trainer": trainer_res,
        }
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
        print(
            f"Exported trainer logprobs + PEFT adapters ({trainer_res['adapted_module_count']} modules, "
            f"{trainer_res['deltanet_module_count']} DeltaNet) -> {cache_path}"
        )
        return 0

    if args.cmd == "vllm-compare":
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        token_seqs = cached["token_seqs"]
        tr = cached["trainer"]
        vl = _run_vllm_side(
            model_path=args.model_path,
            token_seqs=token_seqs,
            deltanet_adapter_dir=tr["deltanet_only"]["adapter_dir"],
            all12_adapter_dir=tr["all12"]["adapter_dir"],
            rank=args.rank,
        )

        def _flat(nested: list[list[float]]) -> list[float]:
            return [x for row in nested for x in row]

        base_stats = compute_logprob_parity_stats(
            _flat(tr["base_logprobs"]),
            _flat(vl["base"]),
            max_abs_tol=args.max_abs_tol,
            mismatch_kl_tol=args.mismatch_kl_tol,
        )
        dn_stats = compute_logprob_parity_stats(
            _flat(tr["deltanet_only"]["logprobs"]),
            _flat(vl["deltanet_only"]),
            vllm_base_logprobs=_flat(vl["base"]),
            max_abs_tol=args.max_abs_tol,
            mismatch_kl_tol=args.mismatch_kl_tol,
        )
        all12_stats = compute_logprob_parity_stats(
            _flat(tr["all12"]["logprobs"]),
            _flat(vl["all12"]),
            vllm_base_logprobs=_flat(vl["base"]),
            max_abs_tol=args.max_abs_tol,
            mismatch_kl_tol=args.mismatch_kl_tol,
        )

        overall_passed = bool(base_stats["passed"] and dn_stats["passed"] and all12_stats["passed"])
        report = {
            "model_path": args.model_path,
            "seeds": cached["seeds"],
            "adapted_module_count": tr["adapted_module_count"],
            "deltanet_module_count": tr["deltanet_module_count"],
            "deltanet_adapter_meta": {
                k: v for k, v in tr["deltanet_only"].items() if k != "logprobs"
            },
            "all12_adapter_meta": {k: v for k, v in tr["all12"].items() if k != "logprobs"},
            "parity": {
                "base_no_lora": base_stats,
                "deltanet_only_lora": dn_stats,
                "all12_lora": all12_stats,
            },
            "passed": overall_passed,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if not overall_passed:
            print("ERROR: Phase D trainer vs. vLLM LoRA logprob parity FAILED!", file=sys.stderr)
            return 1
        print("PASS: Phase D trainer vs. vLLM LoRA logprob parity PASSED (including all 5 DeltaNet projections)!")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
