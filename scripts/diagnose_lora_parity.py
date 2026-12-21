#!/usr/bin/env python3
"""Read-only diagnostic to pinpoint the Stage 3 Phase C smoke LoRA merge parity discrepancy.

Inspects the existing saved run on `/workspace` without mutating any checkpoint or merged weights:
1. Prints `merge_parity_report.json`, key `trainer.log` lines, and `resolved/trainer.json` fields.
2. Inspects `checkpoints/step_1` and `checkpoints/step_2` `mapping.json` + DCP tensors:
   - `lora_A` / `lora_B` dtypes, shapes, non-zero counts, norms, and `scale * (B @ A)` norms.
   - Non-LoRA DCP tensor diffs vs. base HF safetensors (checks whether any non-LoRA weight changed
     and compares exact stored dtypes such as `linear_attn.A_log`).
   - BF16 merge quantization check: fraction of `W_base` elements changed after `(W_base + ΔW).to(bf16)`
     and `||merged_bf16 - W_base_bf16|| / ||ΔW||`.
3. Runs fast GPU forward-pass ablations (~3.5 min total on 1x H100):
   - (M4) `prime-rl`'s own `Qwen3_5ForCausalLM` (FA3 + FLA) on ALL 50 val rows (and first 10 rows
          for apples-to-apples HF comparison): `step_1` (fp32 A_log & bf16 A_log), `lora_B=0` base,
          and `step_2`.
   - (M0-M5) HF `Qwen3_5ForCausalLM` on first `--hf-rows` (default 10) val rows: base, `step_1`
          BF16 hooks (counting 248/248 fired), `step_1` FP32-accumulated hooks, `step_1` in-memory
          BF16 merge, and `step_2` (`LR=1e-4`) BF16 hooks / FP32 hooks / in-memory BF16 merge.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import traceback
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_SRC_DIR = _REPO_ROOT / "src"
for p in (_SCRIPTS_DIR, _SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from merge_and_verify_lora import (
    _compute_heldout_loss,
    _drop_null_fields,
    _extract_view,
    _read_dcp_tensors,
    classify_mapping_entries,
    merge_lora_weight_arrays,
    parse_prime_mapping,
)


def _banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)


def _inspect_logs_and_report(run_dir: Path, merged_dir: Path) -> dict[str, Any]:
    _banner("[1/4] Existing merge_parity_report.json, trainer.log & resolved/trainer.json")
    out: dict[str, Any] = {}

    report_path = merged_dir / "merge_parity_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        out["merge_parity_report"] = report
        print("merge_parity_report.json:")
        print(json.dumps(report, indent=2))
    else:
        print(f"WARNING: {report_path} not found")

    log_candidates = sorted((run_dir / "logs").glob("attempt_*/trainer.log"))
    if log_candidates:
        log_path = log_candidates[-1]
        print(f"\nKey lines from {log_path}:")
        pat = re.compile(
            r"Validation|Step \d+ \||LoRA|Saving|Peak Mem|ERROR|WARN|dtype|precision|async|optim|scheduler|rank=",
            re.IGNORECASE,
        )
        matched_lines: list[str] = []
        for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if pat.search(ln):
                matched_lines.append(ln)
                print("  " + ln)
        out["trainer_log_lines"] = matched_lines
    else:
        print(f"WARNING: no trainer.log under {run_dir / 'logs'}")

    cfg_candidates = sorted((run_dir / "configs").glob("attempt_*/resolved/trainer.json"))
    if cfg_candidates:
        cfg = json.loads(cfg_candidates[-1].read_text(encoding="utf-8"))
        slim = {
            k: cfg.get(k)
            for k in ("max_steps", "model", "optim", "scheduler", "data", "val", "ckpt", "renderer")
            if k in cfg
        }
        out["resolved_trainer_config"] = slim
        print(f"\nResolved trainer config summary ({cfg_candidates[-1]}):")
        print(json.dumps(slim, indent=2)[:4000])
    return out


def _load_step_adapters_and_audit(
    ckpt_dir: Path,
    *,
    base_model: str,
    merged_dir: Path | None = None,
    check_non_lora_vs_base: bool = False,
) -> tuple[dict[str, tuple[Any, Any, float]], dict[str, Any]]:
    import torch
    from safetensors import safe_open
    from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, cached_file

    dcp_dir = ckpt_dir / "trainer"
    mapping_path = dcp_dir / "mapping.json"
    prefix, tensors_spec = parse_prime_mapping(mapping_path)
    lora_entries, view_entries, concat_entries = classify_mapping_entries(tensors_spec)
    scales = sorted({float(spec["scale"]) for spec in lora_entries.values()})

    print(
        f"\nCheckpoint {ckpt_dir.name}: prefix={prefix!r}, total_hf={len(tensors_spec)}, "
        f"lora={len(lora_entries)}, view={len(view_entries)}, concat={len(concat_entries)}, scales={scales}"
    )

    needed_fqns: set[str] = set()
    for spec in lora_entries.values():
        needed_fqns.add(prefix + spec["base"]["from"])
        needed_fqns.add(prefix + spec["lora_a"]["from"])
        needed_fqns.add(prefix + spec["lora_b"]["from"])
    if check_non_lora_vs_base:
        for spec in view_entries.values():
            needed_fqns.add(prefix + spec["from"])

    loaded = _read_dcp_tensors(dcp_dir, sorted(needed_fqns))

    adapters: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    a_dtypes: set[str] = set()
    b_dtypes: set[str] = set()
    base_dtypes: set[str] = set()
    a_maxes: list[float] = []
    b_maxes: list[float] = []
    b_rmses: list[float] = []
    dw_maxes: list[float] = []
    dw_rmses: list[float] = []
    bf16_changed_fracs: list[float] = []
    bf16_norm_ratios: list[float] = []
    bf16_cosines: list[float] = []
    nonzero_b = 0

    for hf_key, spec in sorted(lora_entries.items()):
        w_base = _extract_view(loaded[prefix + spec["base"]["from"]], spec["base"].get("index", []))
        la = _extract_view(loaded[prefix + spec["lora_a"]["from"]], spec["lora_a"].get("index", []))
        lb = _extract_view(loaded[prefix + spec["lora_b"]["from"]], spec["lora_b"].get("index", []))
        scale = float(spec["scale"])
        adapters[hf_key] = (la.detach().cpu(), lb.detach().cpu(), scale)

        a_dtypes.add(str(la.dtype))
        b_dtypes.add(str(lb.dtype))
        base_dtypes.add(str(w_base.dtype))

        la_f = la.float()
        lb_f = lb.float()
        b_max = float(lb_f.abs().max().item())
        if b_max > 0.0:
            nonzero_b += 1
        a_maxes.append(float(la_f.abs().max().item()))
        b_maxes.append(b_max)
        b_rmses.append(float(lb_f.pow(2).mean().sqrt().item()))

        if len(dw_maxes) < 32:
            dw = (lb_f @ la_f).mul_(scale)
            dw_maxes.append(float(dw.abs().max().item()))
            dw_rmses.append(float(dw.pow(2).mean().sqrt().item()))
            w_bf16 = w_base.to(torch.bfloat16)
            m_bf16 = (w_base.float() + dw).to(torch.bfloat16)
            actual_diff = m_bf16.float() - w_bf16.float()
            bf16_changed_fracs.append(float((m_bf16 != w_bf16).float().mean().item()))
            dw_norm = float(dw.norm().item())
            act_norm = float(actual_diff.norm().item())
            if dw_norm > 0:
                bf16_norm_ratios.append(act_norm / dw_norm)
                if act_norm > 0:
                    cos = float((actual_diff * dw).sum().item() / (act_norm * dw_norm))
                    bf16_cosines.append(cos)

    stats: dict[str, Any] = {
        "ckpt": ckpt_dir.name,
        "lora_count": len(lora_entries),
        "nonzero_lora_b": nonzero_b,
        "scales": scales,
        "dtypes": {"base": sorted(base_dtypes), "lora_A": sorted(a_dtypes), "lora_B": sorted(b_dtypes)},
        "lora_A_abs_max": {"min": min(a_maxes), "max": max(a_maxes)},
        "lora_B_abs_max": {"min": min(b_maxes), "median": sorted(b_maxes)[len(b_maxes) // 2], "max": max(b_maxes)},
        "lora_B_rms": {"min": min(b_rmses), "median": sorted(b_rmses)[len(b_rmses) // 2], "max": max(b_rmses)},
        "deltaW_abs_max_sample32": {
            "min": min(dw_maxes),
            "median": sorted(dw_maxes)[len(dw_maxes) // 2],
            "max": max(dw_maxes),
        },
        "deltaW_rms_sample32": {
            "min": min(dw_rmses),
            "median": sorted(dw_rmses)[len(dw_rmses) // 2],
            "max": max(dw_rmses),
        },
        "bf16_rounding_sample32": {
            "mean_frac_elements_changed": sum(bf16_changed_fracs) / max(len(bf16_changed_fracs), 1),
            "mean_norm_ratio_actual_over_dw": sum(bf16_norm_ratios) / max(len(bf16_norm_ratios), 1),
            "mean_cosine_actual_vs_dw": sum(bf16_cosines) / max(len(bf16_cosines), 1),
        },
    }
    print(json.dumps(stats, indent=2))

    if check_non_lora_vs_base:
        idx_file = cached_file(base_model, SAFE_WEIGHTS_INDEX_NAME)
        base_wmap: dict[str, str] = json.loads(Path(idx_file).read_text(encoding="utf-8")).get("weight_map", {})
        by_shard: dict[str, list[str]] = {}
        for k, rel in base_wmap.items():
            if k in view_entries or k in lora_entries:
                by_shard.setdefault(rel, []).append(k)

        changed_non_lora: list[dict[str, Any]] = []
        changed_base_under_lora: list[dict[str, Any]] = []
        hf_fp32_keys: list[str] = []
        hf_dtypes_by_suffix: dict[str, set[str]] = {}

        for rel, keys in sorted(by_shard.items()):
            spath = cached_file(base_model, rel)
            with safe_open(spath, framework="pt", device="cpu") as sf:
                for k in keys:
                    t_hf = sf.get_tensor(k)
                    suffix = k.split(".")[-1]
                    hf_dtypes_by_suffix.setdefault(suffix, set()).add(str(t_hf.dtype))
                    if t_hf.dtype == torch.float32:
                        hf_fp32_keys.append(k)
                    if k in view_entries:
                        spec = view_entries[k]
                        t_dcp = _extract_view(loaded[prefix + spec["from"]], spec.get("index", []))
                        diff = float((t_dcp.float() - t_hf.float()).abs().max().item())
                        if diff > 1e-6:
                            changed_non_lora.append(
                                {
                                    "key": k,
                                    "max_abs_diff": diff,
                                    "hf_dtype": str(t_hf.dtype),
                                    "dcp_dtype": str(t_dcp.dtype),
                                }
                            )
                    elif k in lora_entries:
                        spec = lora_entries[k]
                        t_dcp = _extract_view(loaded[prefix + spec["base"]["from"]], spec["base"].get("index", []))
                        diff = float((t_dcp.float() - t_hf.float()).abs().max().item())
                        if diff > 1e-6:
                            changed_base_under_lora.append({"key": k, "max_abs_diff": diff})

        non_lora_audit = {
            "hf_fp32_key_count": len(hf_fp32_keys),
            "hf_fp32_keys_sample": hf_fp32_keys[:10],
            "changed_non_lora_count": len(changed_non_lora),
            "changed_non_lora_sample": changed_non_lora[:10],
            "changed_base_under_lora_count": len(changed_base_under_lora),
            "changed_base_under_lora_sample": changed_base_under_lora[:10],
            "hf_dtypes_by_suffix": {k: sorted(v) for k, v in sorted(hf_dtypes_by_suffix.items())},
        }
        stats["non_lora_vs_base_audit"] = non_lora_audit
        print("\nNon-LoRA & Base-weight diff audit (DCP step_1 vs HF Qwen/Qwen3.5-9B):")
        print(json.dumps(non_lora_audit, indent=2))

        if merged_dir is not None and (merged_dir / "model.safetensors.index.json").is_file():
            m_wmap = json.loads((merged_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            sample_a_log = next((k for k in m_wmap if k.endswith("A_log")), None)
            sample_lora = next(iter(sorted(lora_entries.keys())))
            merged_checks: dict[str, Any] = {}
            if sample_a_log:
                with safe_open(str(merged_dir / m_wmap[sample_a_log]), framework="pt", device="cpu") as sf:
                    t_m = sf.get_tensor(sample_a_log)
                t_dcp = _extract_view(
                    loaded[prefix + view_entries[sample_a_log]["from"]],
                    view_entries[sample_a_log].get("index", []),
                )
                merged_checks["sample_A_log"] = {
                    "key": sample_a_log,
                    "merged_dtype": str(t_m.dtype),
                    "dcp_dtype": str(t_dcp.dtype),
                    "max_abs_diff": float((t_m.float() - t_dcp.float()).abs().max().item()),
                }
            with safe_open(str(merged_dir / m_wmap[sample_lora]), framework="pt", device="cpu") as sf:
                t_m_lora = sf.get_tensor(sample_lora)
            spec = lora_entries[sample_lora]
            w_b = _extract_view(loaded[prefix + spec["base"]["from"]], spec["base"].get("index", []))
            la = _extract_view(loaded[prefix + spec["lora_a"]["from"]], spec["lora_a"].get("index", []))
            lb = _extract_view(loaded[prefix + spec["lora_b"]["from"]], spec["lora_b"].get("index", []))
            expected = merge_lora_weight_arrays(w_b, la, lb, float(spec["scale"])).to(torch.bfloat16)
            merged_checks["sample_lora_weight"] = {
                "key": sample_lora,
                "merged_dtype": str(t_m_lora.dtype),
                "max_abs_diff_vs_expected_bf16": float((t_m_lora.float() - expected.float()).abs().max().item()),
            }
            stats["merged_dir_spotcheck"] = merged_checks
            print("\nMerged dir spot-check:")
            print(json.dumps(merged_checks, indent=2))

    loaded.clear()
    gc.collect()
    return adapters, stats


def _attach_hooks_with_mode(
    model: Any,
    adapters: dict[str, tuple[Any, Any, float]],
    *,
    fp32_accum: bool,
) -> tuple[list[Any], dict[str, int]]:
    import torch

    named_modules = dict(model.named_modules())
    handles: list[Any] = []
    call_counts: dict[str, int] = {}

    for hf_weight_key, (lora_a_cpu, lora_b_cpu, scale) in adapters.items():
        mod_name = hf_weight_key[: -len(".weight")]
        candidates = [
            mod_name,
            mod_name.replace("model.language_model.", "model."),
            f"model.language_model.{mod_name.removeprefix('model.')}",
        ]
        target_mod = next((named_modules[c] for c in candidates if c in named_modules), None)
        if target_mod is None:
            raise KeyError(f"Could not find module for {hf_weight_key!r}")

        dev = target_mod.weight.device
        dtype = torch.float32 if fp32_accum else target_mod.weight.dtype
        la = lora_a_cpu.to(device=dev, dtype=dtype)
        lb = lora_b_cpu.to(device=dev, dtype=dtype)
        sc = float(scale)
        call_counts[hf_weight_key] = 0

        def _make_hook(key: str, a_mat: torch.Tensor, b_mat: torch.Tensor, scaling: float) -> Any:
            def _hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> Any:
                call_counts[key] += 1
                x = inputs[0]
                if fp32_accum:
                    x2d = x.reshape(-1, x.shape[-1]).float()
                    delta = (x2d @ a_mat.T) @ b_mat.T
                    return (output.float() + scaling * delta.reshape(*x.shape[:-1], -1)).to(output.dtype)
                x2d = x.reshape(-1, x.shape[-1])
                delta = (x2d @ a_mat.T) @ b_mat.T
                return output + scaling * delta.reshape(*x.shape[:-1], -1)

            return _hook

        handles.append(target_mod.register_forward_hook(_make_hook(hf_weight_key, la, lb, sc)))
    return handles, call_counts


def _apply_in_memory_merge(
    model: Any,
    adapters: dict[str, tuple[Any, Any, float]],
) -> dict[str, Any]:
    """In-place merge adapters into `model` weights on GPU; return original CPU backups."""
    import torch

    named_modules = dict(model.named_modules())
    backups: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for hf_weight_key, (lora_a_cpu, lora_b_cpu, scale) in adapters.items():
            mod_name = hf_weight_key[: -len(".weight")]
            candidates = [
                mod_name,
                mod_name.replace("model.language_model.", "model."),
                f"model.language_model.{mod_name.removeprefix('model.')}",
            ]
            target_mod = next((named_modules[c] for c in candidates if c in named_modules), None)
            if target_mod is None:
                raise KeyError(f"Could not find module for {hf_weight_key!r}")
            w = target_mod.weight
            backups[hf_weight_key] = w.detach().cpu().clone()
            la = lora_a_cpu.to(device=w.device, dtype=torch.float32)
            lb = lora_b_cpu.to(device=w.device, dtype=torch.float32)
            merged = (w.float() + float(scale) * (lb @ la)).to(w.dtype)
            w.copy_(merged)
    return backups


def _restore_backups(model: Any, backups: dict[str, Any]) -> None:
    import torch

    named_modules = dict(model.named_modules())
    with torch.no_grad():
        for hf_weight_key, orig_cpu in backups.items():
            mod_name = hf_weight_key[: -len(".weight")]
            candidates = [
                mod_name,
                mod_name.replace("model.language_model.", "model."),
                f"model.language_model.{mod_name.removeprefix('model.')}",
            ]
            target_mod = next(named_modules[c] for c in candidates if c in named_modules)
            target_mod.weight.copy_(orig_cpu.to(device=target_mod.weight.device, dtype=target_mod.weight.dtype))


def _eval_prime_rl_model_directly(
    step1_dir: Path,
    step2_dir: Path | None,
    base_model: str,
    val_samples: list[dict[str, Any]],
    hf_rows: int,
) -> dict[str, Any]:
    """Load prime-rl's own Qwen3_5ForCausalLM directly from DCP and score all 50 (and first hf_rows)."""
    import torch
    from prime_rl.configs.components.trainer.model import LoRAConfig
    from prime_rl.trainer.lora import apply_lora_to_model
    from prime_rl.trainer.models import get_custom_causal_lm_cls, get_custom_vlm_cls
    from prime_rl.trainer.models.layers.lm_head import IGNORE_INDEX, inject_prime_lm_head
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(base_model, attn_implementation="flash_attention_3")
    cfg.use_cache = False
    for sub_k in getattr(cfg, "sub_configs", {}):
        sub = getattr(cfg, sub_k, None)
        if sub is not None and hasattr(sub, "use_cache"):
            sub.use_cache = False
    if hasattr(cfg, "language_model_only"):
        cfg.language_model_only = True

    model_cls = get_custom_vlm_cls(cfg) or get_custom_causal_lm_cls(cfg)
    print(f"Instantiating prime-rl {model_cls.__name__} in bfloat16 (FA3 + FLA)...")
    prime_model = model_cls.from_config(cfg, attn_implementation="flash_attention_3", dtype=torch.bfloat16)
    inject_prime_lm_head(prime_model, chunk_size=4096)
    lora_cfg = LoRAConfig(
        rank=32,
        alpha=64.0,
        dropout=0.0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
        ],
    )
    apply_lora_to_model(prime_model, lora_cfg)

    def _load_dcp_into(target_model: Any, ckpt_dir: Path, *, a_log_fp32: bool = True) -> None:
        dcp_dir = ckpt_dir / "trainer"
        reader = FileSystemReader(dcp_dir)
        meta = reader.read_metadata()
        sd_keys = list(target_model.state_dict().keys())
        load_dict: dict[str, torch.Tensor] = {}
        missing_in_dcp: list[str] = []
        for k in sd_keys:
            dcp_k = f"app.model.{k}"
            if dcp_k in meta.state_dict_metadata:
                tmeta = meta.state_dict_metadata[dcp_k]
                load_dict[dcp_k] = torch.empty(tmeta.size, dtype=tmeta.properties.dtype, device="cpu")
            else:
                missing_in_dcp.append(k)
        dcp_load(load_dict, storage_reader=reader)
        mapped_sd: dict[str, torch.Tensor] = {}
        for k, v in load_dict.items():
            short_k = k.removeprefix("app.model.")
            if a_log_fp32 and short_k.endswith("linear_attn.A_log"):
                mapped_sd[short_k] = v.float()
            else:
                mapped_sd[short_k] = v.to(torch.bfloat16) if v.is_floating_point() else v
        incomp = target_model.load_state_dict(mapped_sd, strict=False)
        print(
            f"  Loaded {ckpt_dir.name} (a_log_fp32={a_log_fp32}): matched={len(load_dict)}/{len(sd_keys)}, "
            f"dcp_missing={len(missing_in_dcp)}, sd_missing={len(incomp.missing_keys)}, "
            f"sd_unexpected={len(incomp.unexpected_keys)}"
        )
        del load_dict, mapped_sd
        gc.collect()

    _load_dcp_into(prime_model, step1_dir, a_log_fp32=True)
    prime_model.to("cuda")
    prime_model.init_buffers_post_meta()
    for name, p in prime_model.named_parameters():
        if name.endswith("linear_attn.A_log"):
            p.data = p.data.float()
    prime_model.eval()

    def _score_prime(target_model: Any) -> tuple[float, float]:
        tot_loss_50 = 0.0
        tot_tok_50 = 0
        tot_loss_k = 0.0
        tot_tok_k = 0
        with torch.no_grad():
            for idx, sample in enumerate(val_samples):
                inp = torch.tensor([sample["input_ids"]], dtype=torch.long, device="cuda")
                pos = torch.arange(inp.shape[1], dtype=torch.long, device="cuda").unsqueeze(0)
                tgt = torch.tensor([sample["target_ids"]], dtype=torch.long, device="cuda")
                msk = torch.tensor([sample["loss_mask"]], dtype=torch.bool, device="cuda")
                labels = tgt.masked_fill(~msk, IGNORE_INDEX)
                seq_lens = torch.tensor([inp.shape[1]], dtype=torch.long, device="cuda")
                out = target_model(input_ids=inp, position_ids=pos, seq_lens=seq_lens, labels=labels)
                ls = float(out["loss"].item())
                tk = int(msk.sum().item())
                tot_loss_50 += ls
                tot_tok_50 += tk
                if idx < hf_rows:
                    tot_loss_k += ls
                    tot_tok_k += tk
        return tot_loss_50 / float(tot_tok_50), tot_loss_k / float(tot_tok_k)

    s1_fp32_50, s1_fp32_k = _score_prime(prime_model)
    print(f"  [M4a] prime-rl step_1 (bf16 LoRA, fp32 A_log):  all50={s1_fp32_50:.6f} | first{hf_rows}={s1_fp32_k:.6f}")

    # Test narrowing A_log to bf16 inside prime-rl model
    a_log_backups: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, p in prime_model.named_parameters():
            if name.endswith("linear_attn.A_log"):
                a_log_backups[name] = p.data.clone()
                p.data = p.data.to(torch.bfloat16)
    s1_bf16a_50, s1_bf16a_k = _score_prime(prime_model)
    print(f"  [M4b] prime-rl step_1 (bf16 LoRA, bf16 A_log):  all50={s1_bf16a_50:.6f} | first{hf_rows}={s1_bf16a_k:.6f}")
    with torch.no_grad():
        for name, p in prime_model.named_parameters():
            if name in a_log_backups:
                p.data = a_log_backups[name]

    # Zero lora_B to check exact base match (should equal 0.5601)
    with torch.no_grad():
        for name, p in prime_model.named_parameters():
            if "lora_B" in name:
                p.zero_()
    base_50, base_k = _score_prime(prime_model)
    print(f"  [M4c] prime-rl base (lora_B=0, fp32 A_log):     all50={base_50:.6f} | first{hf_rows}={base_k:.6f}")

    out_dict: dict[str, Any] = {
        "M4a_prime_step1_fp32_Alog": {"all50": round(s1_fp32_50, 6), f"first{hf_rows}": round(s1_fp32_k, 6)},
        "M4b_prime_step1_bf16_Alog": {"all50": round(s1_bf16a_50, 6), f"first{hf_rows}": round(s1_bf16a_k, 6)},
        "M4c_prime_base_zero_B": {"all50": round(base_50, 6), f"first{hf_rows}": round(base_k, 6)},
    }

    if step2_dir is not None and (step2_dir / "trainer" / ".metadata").is_file():
        _load_dcp_into(prime_model, step2_dir, a_log_fp32=True)
        for name, p in prime_model.named_parameters():
            if name.endswith("linear_attn.A_log"):
                p.data = p.data.float()
        s2_50, s2_k = _score_prime(prime_model)
        print(f"  [M4d] prime-rl step_2 (bf16 LoRA, fp32 A_log):  all50={s2_50:.6f} | first{hf_rows}={s2_k:.6f}")
        out_dict["M4d_prime_step2_fp32_Alog"] = {"all50": round(s2_50, 6), f"first{hf_rows}": round(s2_k, 6)}

    del prime_model
    gc.collect()
    torch.cuda.empty_cache()
    return out_dict


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/workspace/runs/stage3/cosmreg-v024-sft-qwen35-9b-lora-smoke2-20261221_220841"),
    )
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=Path("/workspace/merged/sft_smoke_step1_bf16"),
    )
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        default=Path("/root/cosmreg-gym/data_rl/stage3/sft_qwen35_reasoning/validation.jsonl"),
    )
    parser.add_argument("--hf-rows", type=int, default=10, help="Val rows for slower eager-HF ablations (default: 10)")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("/workspace/runs/stage3/parity_diagnostic.json"),
    )
    args = parser.parse_args()

    results: dict[str, Any] = {}
    results["logs_and_report"] = _inspect_logs_and_report(args.run_dir, args.merged_dir)

    _banner("[2/4] Auditing checkpoints/step_1 and checkpoints/step_2 DCP tensors")
    step1_dir = args.run_dir / "checkpoints" / "step_1"
    step2_dir = args.run_dir / "checkpoints" / "step_2"
    step1_adapters, step1_stats = _load_step_adapters_and_audit(
        step1_dir,
        base_model=args.base_model,
        merged_dir=args.merged_dir,
        check_non_lora_vs_base=True,
    )
    results["step_1_audit"] = step1_stats

    step2_adapters: dict[str, tuple[Any, Any, float]] | None = None
    if (step2_dir / "trainer" / "mapping.json").is_file():
        step2_adapters, step2_stats = _load_step_adapters_and_audit(
            step2_dir,
            base_model=args.base_model,
            check_non_lora_vs_base=False,
        )
        results["step_2_audit"] = step2_stats

    _banner("[3/4] Rendering 50 held-out validation samples (Qwen35Renderer)")
    import torch
    from renderers import Qwen35RendererConfig
    from renderers.base import build_training_sample, create_renderer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    renderer = create_renderer(tokenizer, Qwen35RendererConfig(enable_thinking=True))
    val_samples: list[dict[str, Any]] = []
    for raw in args.val_jsonl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        msgs = [_drop_null_fields(m) for m in row["messages"]]
        tools = [_drop_null_fields(t) for t in row.get("tools") or []]
        sample = build_training_sample(renderer, msgs, tools=tools, ensure_final_stop=True)
        ids = list(sample.token_ids)
        mask = list(sample.loss_mask)
        val_samples.append(
            {"input_ids": ids[:-1][:32768], "target_ids": ids[1:][:32768], "loss_mask": mask[1:][:32768]}
        )
    total_trainable_tokens = sum(sum(1 for x in s["loss_mask"] if x) for s in val_samples)
    print(f"Rendered {len(val_samples)} val samples ({total_trainable_tokens:,} trainable tokens).")
    hf_subset = val_samples[: args.hf_rows]

    _banner(f"[4/4] GPU Forward-Pass Ablations (prime-rl all 50 + HF first {len(hf_subset)})")
    gpu_results: dict[str, Any] = {"hf_rows": len(hf_subset)}

    # 4A. prime-rl's own Qwen3_5ForCausalLM FIRST (fast FA3 + FLA, all 50 rows + first hf_rows)
    try:
        gpu_results["M4_prime_rl_direct"] = _eval_prime_rl_model_directly(
            step1_dir,
            step2_dir if step2_adapters is not None else None,
            args.base_model,
            val_samples,
            len(hf_subset),
        )
    except (RuntimeError, ValueError, KeyError, OSError, ImportError, AttributeError, TypeError):
        tb = traceback.format_exc()
        print("M4 prime-rl direct check raised an error (non-fatal):\n" + tb)
        gpu_results["M4_error"] = tb

    # 4B. HF Base + hooks + in-memory merge ablations on first hf_rows
    base_m = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16).to("cuda")
    base_m.eval()
    a_log_dtypes = sorted({str(p.dtype) for n, p in base_m.named_parameters() if n.endswith("A_log")})
    gpu_results["hf_base_A_log_dtypes"] = a_log_dtypes
    print(f"\nHF base_m A_log param dtypes after from_pretrained(dtype=bf16): {a_log_dtypes}")

    m0 = _compute_heldout_loss(base_m, hf_subset)
    gpu_results["M0_hf_base_bf16"] = round(m0, 6)
    print(f"  [M0] HF base (bf16, first{len(hf_subset)}):                               {m0:.6f}")

    h1, counts1 = _attach_hooks_with_mode(base_m, step1_adapters, fp32_accum=False)
    m1 = _compute_heldout_loss(base_m, hf_subset)
    for h in h1:
        h.remove()
    fired_248 = sum(1 for c in counts1.values() if c > 0)
    gpu_results["M1_hf_step1_hooks_bf16"] = round(m1, 6)
    gpu_results["M1_hooks_fired"] = f"{fired_248}/{len(counts1)}"
    print(f"  [M1] HF base + step_1 hooks (bf16, fired={fired_248}/{len(counts1)}):   {m1:.6f}")

    h2, _ = _attach_hooks_with_mode(base_m, step1_adapters, fp32_accum=True)
    m2 = _compute_heldout_loss(base_m, hf_subset)
    for h in h2:
        h.remove()
    gpu_results["M2_hf_step1_hooks_fp32_accum"] = round(m2, 6)
    print(f"  [M2] HF base + step_1 hooks (fp32 accum):                {m2:.6f}")

    backups1 = _apply_in_memory_merge(base_m, step1_adapters)
    m3 = _compute_heldout_loss(base_m, hf_subset)
    _restore_backups(base_m, backups1)
    del backups1
    gpu_results["M3_hf_step1_inmemory_bf16_merge"] = round(m3, 6)
    print(f"  [M3] HF base + step_1 in-memory bf16 merge (base A_log): {m3:.6f}")

    if step2_adapters is not None:
        h5a, _ = _attach_hooks_with_mode(base_m, step2_adapters, fp32_accum=False)
        m5a = _compute_heldout_loss(base_m, hf_subset)
        for h in h5a:
            h.remove()
        h5b, _ = _attach_hooks_with_mode(base_m, step2_adapters, fp32_accum=True)
        m5b = _compute_heldout_loss(base_m, hf_subset)
        for h in h5b:
            h.remove()
        backups2 = _apply_in_memory_merge(base_m, step2_adapters)
        m5c = _compute_heldout_loss(base_m, hf_subset)
        _restore_backups(base_m, backups2)
        del backups2
        gpu_results["M5a_hf_step2_hooks_bf16"] = round(m5a, 6)
        gpu_results["M5b_hf_step2_hooks_fp32_accum"] = round(m5b, 6)
        gpu_results["M5c_hf_step2_inmemory_bf16_merge"] = round(m5c, 6)
        print(f"  [M5a] HF base + step_2 (LR=1e-4) hooks (bf16):           {m5a:.6f}")
        print(f"  [M5b] HF base + step_2 (LR=1e-4) hooks (fp32 accum):     {m5b:.6f}")
        print(f"  [M5c] HF base + step_2 (LR=1e-4) in-memory bf16 merge:   {m5c:.6f}")

    del base_m
    gc.collect()
    torch.cuda.empty_cache()

    if args.merged_dir.is_dir() and (args.merged_dir / "config.json").is_file():
        disk_m = AutoModelForCausalLM.from_pretrained(str(args.merged_dir), dtype=torch.bfloat16).to("cuda")
        disk_m.eval()
        disk_a_log_dtypes = sorted({str(p.dtype) for n, p in disk_m.named_parameters() if n.endswith("A_log")})
        m3b = _compute_heldout_loss(disk_m, hf_subset)
        gpu_results["M3b_hf_disk_merged_dir"] = round(m3b, 6)
        gpu_results["disk_merged_A_log_dtypes"] = disk_a_log_dtypes
        print(
            f"  [M3b] HF reloaded disk merged dir (first{len(hf_subset)}, A_log={disk_a_log_dtypes}): {m3b:.6f}"
        )
        del disk_m
        gc.collect()
        torch.cuda.empty_cache()

    results["gpu_ablations"] = gpu_results
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    _banner("SUMMARY")
    print(json.dumps(gpu_results, indent=2))
    print(f"Saved full diagnostic report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
