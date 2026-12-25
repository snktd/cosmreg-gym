#!/usr/bin/env bash
# CosmReg-Gym Stage 3 (Phase D) — GRPO Launcher (`prime-rl@ae84c92`, 2x H100 80GB)
# Supports both:
#   - `RUN_MODE=dryrun5` (default): 5-step dry run (`MAX_RUNTIME_SECONDS=2460`, $6 cap at $8.75/hr)
#   - `RUN_MODE=pilot30`: 30-step GRPO pilot (`configs/stage3/rl_grpo_qwen3_5_9b.toml`,
#     `MAX_RUNTIME_SECONDS=9000` = 150 min, `STEP1_START_DEADLINE_SECONDS=1200` = 20-min step-1 abort,
#     copies & SHA-256-verifies LoRA adapters for steps 10, 20, 30 to `/workspace` immediately as each
#     is written; watchdog & crash paths also save the newest adapter; NEVER copies 18 GB checkpoints).
#
# Budget / Safety Guarantees:
# - Designed for 2x H100 80GB (`num_infer_gpus=1`, `num_train_gpus=1`), `GPU_HOURLY_RATE_USD=8.75`,
#   `STEP1_START_DEADLINE_SECONDS=1200` (abort + stop pod if trainer step 1 hasn't started by min 20),
#   `AUTO_STOP_POD=1`.
# - Watchdog kills all descendant processes + the process group, saves the newest LoRA adapter to
#   `/workspace` (verified size + SHA-256), preserves logs/metrics/traces, and calls `runpodctl stop pod`
#   directly (since bash defers TERM traps until foreground commands return).
# - Crash/exit cleanup trap also saves the newest LoRA adapter to `/workspace` (verified size + SHA-256),
#   never copies 18 GB `checkpoints/`, and stops the pod.
# - Single-instance `flock` lock: accidental duplicate launches exit immediately WITHOUT stopping pod.
# - Repo checkout is pinned to exact commit SHA (`REPO_COMMIT`, NOT branch tip).
# - Preflight BEFORE any install:
#     1. Confirms `REPO_COMMIT` is pinned (7-40 hex SHA).
#     2. Confirms >= 2 GPUs visible via nvidia-smi, driver >= 580, CUDA >= 13.0.
#     3. Confirms nvcc + gcc + g++ present (mamba-ssm builds from source).
#     4. Confirms free disk on /root (>= 50 GiB) and /workspace (>= 20 GiB).
#     5. Confirms /workspace/merged/sft_v3_step160_bf16 exists AND its merge_parity_report.json
#        has `parity_gate.passed == true`.
# - Pinned stack verified BEFORE launching RL:
#     * `prime-rl@ae84c92` (`uv sync --extra gpu --extra flash-attn-3 --extra flash-attn --extra disagg`)
#     * `vllm==0.35.0`, `vllm-router==0.2.9`, `transformers==5.22.2`, and `cosmreg==0.2.5`
#     * Phase B chat_template SHA-256 (`a4aee8af...f715`) & generation_config parity
#     * `cosmreg-gym` native verifiers.v1 taskset installed editable (`--no-deps`)
#     * Exact tool-schema parity: tools advertised by `CosmRegToolset` == `env.get_tool_definitions()`
#     * RLConfig schema validated: `batch_size=32`, `group_size=8`, `max_staleness=1`,
#       `max_inflight=64`, `lr=2e-5`, `compile="None"`, `keep_last=1`, seeds 4000..4999 (`split="train"`),
#       ZERO `ood_test`
#
# Usage (download to a file and execute — never `curl | bash`):
#   SHA="<EXACT_COMMIT_SHA>"
#   curl -fsSL "https://raw.githubusercontent.com/snktd/cosmreg-gym/${SHA}/scripts/runpod_phase_d_grpo_dryrun5.sh" -o /tmp/runpod_phase_d_grpo.sh
#   chmod +x /tmp/runpod_phase_d_grpo.sh
#   # 30-step pilot (DO NOT LAUNCH until approved):
#   nohup env RUN_MODE=pilot30 REPO_COMMIT="${SHA}" GPU_HOURLY_RATE_USD=8.75 MAX_RUNTIME_SECONDS=9000 STEP1_START_DEADLINE_SECONDS=1200 AUTO_STOP_POD=1 \
#     bash /tmp/runpod_phase_d_grpo.sh > /workspace/phase_d_pilot30.log 2>&1 &
#   tail -f /workspace/phase_d_pilot30.log

set -euo pipefail

T_SCRIPT_START="$(date +%s)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Run mode (`dryrun5` | `pilot30`)
RUN_MODE="${RUN_MODE:-dryrun5}"
if [[ "${RUN_MODE}" != "dryrun5" && "${RUN_MODE}" != "pilot30" ]]; then
  echo "ERROR: Invalid RUN_MODE='${RUN_MODE}' (expected 'dryrun5' or 'pilot30')." >&2
  exit 2
fi

# Pinned revisions & invariants
PRIME_RL_REPO="${PRIME_RL_REPO:-https://github.com/PrimeIntellect-ai/prime-rl.git}"
PRIME_RL_COMMIT="${PRIME_RL_COMMIT:-ae84c92}"
COSMREG_REPO="${COSMREG_REPO:-https://github.com/snktd/cosmreg-gym.git}"
REPO_BRANCH="${REPO_BRANCH:-stage3-phase34}"
REPO_COMMIT="${REPO_COMMIT:-}"
ALLOW_UNPINNED_BRANCH="${ALLOW_UNPINNED_BRANCH:-0}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-5.22.2}"
EXPECTED_COSMREG_VERSION="${EXPECTED_COSMREG_VERSION:-0.2.5}"
EXPECTED_CHAT_TEMPLATE_SHA256="${EXPECTED_CHAT_TEMPLATE_SHA256:-a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715}"

# Paths (force all cache dirs onto fast local /root disk; RunPod templates sometimes pre-set
# UV_CACHE_DIR=/workspace/.cache/uv on an Object Store FUSE mount where chmod fails with EPERM)
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
REPO_DIR="${REPO_DIR:-/root/cosmreg-gym}"
PRIME_RL_DIR="${PRIME_RL_DIR:-/root/prime-rl}"
HF_HOME="${HF_HOME_OVERRIDE:-/root/hf_cache}"
UV_CACHE_DIR="/root/.cache/uv_phase_d"
XDG_CACHE_HOME="/root/.cache"
TRITON_CACHE_DIR="/root/.cache/triton"
TORCH_EXTENSIONS_DIR="/root/.cache/torch_extensions"
FLASHINFER_WORKSPACE_BASE="/root/.cache/flashinfer"
TMPDIR="/tmp"
MODEL_DIR="${MODEL_DIR:-/workspace/merged/sft_v3_step160_bf16}"
PERSIST_RUN_ROOT="${RUN_ROOT:-${WORKSPACE_ROOT}/runs/stage3}"
USE_LOCAL_RUN_DIR="${USE_LOCAL_RUN_DIR:-1}"
SHM_INIT_FREE_GB="$(df -BG --output=avail /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
if [[ -n "${RUN_ROOT_OVERRIDE:-}" ]]; then
  RUN_ROOT="${RUN_ROOT_OVERRIDE}"
elif [[ "${USE_LOCAL_RUN_DIR}" == "1" && -n "${SHM_INIT_FREE_GB}" && "${SHM_INIT_FREE_GB}" -ge 70 ]]; then
  # On RunPod Object Store (FUSE.GEESEFS), writing one 18 GiB DCP checkpoint takes ~7 min.
  # With `ckpt.keep_last = 1`, peak /dev/shm usage is ~17.5 GiB staged model + ~37 GiB checkpoint
  # swap = ~55 GiB (leaving >175 GiB free on a 234 GiB /dev/shm 2x H100 pod).
  # Compact LoRA adapters (~173 MB each) are persisted to /workspace immediately as written;
  # 18 GiB RAM checkpoints are NEVER copied to /workspace.
  RUN_ROOT="/dev/shm/phase_d_runs"
else
  RUN_ROOT="${PERSIST_RUN_ROOT}"
fi

if [[ "${RUN_MODE}" == "pilot30" ]]; then
  RUN_NAME="${RUN_NAME_OVERRIDE:-cosmreg-v025-grpo-qwen35-9b-lora-pilot30}"
  RL_TOML_REL="${RL_TOML_REL:-configs/stage3/rl_grpo_qwen3_5_9b.toml}"
  EXPECTED_MAX_STEPS="${EXPECTED_MAX_STEPS:-30}"
  MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-9000}"
  UPLOAD_DIR="${UPLOAD_DIR:-${WORKSPACE_ROOT}/phase_d_pilot30_upload}"
  ADAPTER_SAVE_DIR="${ADAPTER_SAVE_DIR:-${WORKSPACE_ROOT}/adapters/${RUN_NAME}}"
  ADAPTER_SAVE_STEPS="${ADAPTER_SAVE_STEPS:-10,20,30}"
  REPORT_JSON="${PERSIST_RUN_ROOT}/phase_d_pilot30_gate_report.json"
  VRAM_LOG="/tmp/phase_d_pilot30_vram.log"
  LOCK_FILE="/tmp/phase_d_pilot30.lock"
else
  RUN_NAME="${RUN_NAME_OVERRIDE:-cosmreg-v024-grpo-qwen35-9b-lora-dryrun5}"
  RL_TOML_REL="${RL_TOML_REL:-configs/stage3/rl_grpo_qwen3_5_9b_dryrun5.toml}"
  EXPECTED_MAX_STEPS="${EXPECTED_MAX_STEPS:-5}"
  MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-2460}"
  UPLOAD_DIR="${UPLOAD_DIR:-${WORKSPACE_ROOT}/phase_d_dryrun5_upload}"
  ADAPTER_SAVE_DIR="${ADAPTER_SAVE_DIR:-${WORKSPACE_ROOT}/adapters/${RUN_NAME}}"
  ADAPTER_SAVE_STEPS="${ADAPTER_SAVE_STEPS:-}"
  REPORT_JSON="${PERSIST_RUN_ROOT}/phase_d_dryrun5_gate_report.json"
  VRAM_LOG="/tmp/phase_d_dryrun5_vram.log"
  LOCK_FILE="/tmp/phase_d_dryrun5.lock"
fi

RUN_DIR="${RUN_ROOT}/${RUN_NAME}"
RL_LOG="${PERSIST_RUN_ROOT}/${RUN_NAME}_rl.log"
SHIFT_JSON="${RUN_DIR}/step1_vllm_shift.json"
TIMINGS_JSON="${UPLOAD_DIR}/timings.json"

# Cap & preflight thresholds (keep 20-min step-1 abort across both modes)
STEP1_START_DEADLINE_SECONDS="${STEP1_START_DEADLINE_SECONDS:-1200}"
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
GPU_HOURLY_RATE_USD="${GPU_HOURLY_RATE_USD:-8.75}"
MIN_GPUS="${MIN_GPUS:-2}"
MIN_DRIVER_MAJOR="${MIN_DRIVER_MAJOR:-580}"
MIN_CUDA_MAJOR="${MIN_CUDA_MAJOR:-13}"
MIN_ROOT_FREE_GB="${MIN_ROOT_FREE_GB:-50}"
MIN_WORKSPACE_FREE_GB="${MIN_WORKSPACE_FREE_GB:-20}"
ALLOW_EXISTING_RUN_DIR="${ALLOW_EXISTING_RUN_DIR:-0}"
STAGE_MODEL_LOCAL="${STAGE_MODEL_LOCAL:-1}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"
ADAPTER_POLL_INTERVAL_S="${ADAPTER_POLL_INTERVAL_S:-1.0}"

# Phase timing accumulators (seconds; empty until phase finishes)
DUR_COSMREG_INSTALL_S=""
DUR_PRIME_RL_INSTALL_S=""
DUR_MODEL_STAGING_S=""
DUR_PREFLIGHT3_S=""
DUR_RL_WALL_S=""
DUR_SHIFT_CHECK_S=""
DUR_VERIFY_S=""

export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export UV_CACHE_DIR
export UV_LINK_MODE="copy"
export XDG_CACHE_HOME
export TRITON_CACHE_DIR
export TORCH_EXTENSIONS_DIR
export FLASHINFER_WORKSPACE_BASE
export TMPDIR
export HF_HOME
export WANDB_MODE="disabled"

WATCHDOG_PID=""
VRAM_MON_PID=""
STEP1_SNAP_PID=""
ADAPTER_WATCH_PID=""
CLEANUP_RAN=0

resolve_adapter_helper() {
  if [[ -f "${REPO_DIR}/scripts/persist_grpo_adapters.py" ]]; then
    echo "${REPO_DIR}/scripts/persist_grpo_adapters.py"
  elif [[ -f "${SCRIPT_DIR}/persist_grpo_adapters.py" ]]; then
    echo "${SCRIPT_DIR}/persist_grpo_adapters.py"
  else
    echo ""
  fi
}

persist_newest_adapter_to_workspace() {
  local trigger="${1:-crash}"
  local target_run_dir="${2:-${RUN_DIR}}"
  local helper
  helper="$(resolve_adapter_helper)"
  if [[ -z "${helper}" || -z "${ADAPTER_SAVE_DIR}" || ! -d "${target_run_dir}/broadcasts" ]]; then
    return 0
  fi
  mkdir -p "${ADAPTER_SAVE_DIR}" "${UPLOAD_DIR}" 2>/dev/null || true
  python3 "${helper}" save-newest \
    --run-dir "${target_run_dir}" \
    --dest-dir "${ADAPTER_SAVE_DIR}" \
    --target-steps "${ADAPTER_SAVE_STEPS}" \
    --trigger "${trigger}" || true
  if [[ -f "${ADAPTER_SAVE_DIR}/adapter_manifest.json" ]]; then
    cp -f "${ADAPTER_SAVE_DIR}/adapter_manifest.json" "${UPLOAD_DIR}/adapter_manifest.json" 2>/dev/null || true
  fi
}

start_adapter_watcher() {
  local helper
  helper="$(resolve_adapter_helper)"
  if [[ -z "${helper}" || -z "${ADAPTER_SAVE_STEPS}" || -z "${ADAPTER_SAVE_DIR}" ]]; then
    return 0
  fi
  mkdir -p "${ADAPTER_SAVE_DIR}" 2>/dev/null || true
  (
    exec 9>&- 2>/dev/null || true
    exec python3 "${helper}" watch \
      --run-dir "${RUN_DIR}" \
      --dest-dir "${ADAPTER_SAVE_DIR}" \
      --target-steps "${ADAPTER_SAVE_STEPS}" \
      --poll-interval "${ADAPTER_POLL_INTERVAL_S}"
  ) &
  ADAPTER_WATCH_PID=$!
}

stop_adapter_watcher() {
  if [[ -z "${ADAPTER_WATCH_PID}" ]]; then
    return 0
  fi
  local child
  for child in $(ps -o pid= --ppid "${ADAPTER_WATCH_PID}" 2>/dev/null || true); do
    kill -TERM "${child}" 2>/dev/null || true
  done
  if kill -0 "${ADAPTER_WATCH_PID}" 2>/dev/null; then
    kill -TERM "${ADAPTER_WATCH_PID}" 2>/dev/null || true
    wait "${ADAPTER_WATCH_PID}" 2>/dev/null || true
  fi
  ADAPTER_WATCH_PID=""
}

write_timings_json() {
  local out_file="${1:-${TIMINGS_JSON}}"
  local now_s
  now_s="$(date +%s)"
  local total_s=$(( now_s - T_SCRIPT_START ))
  mkdir -p "$(dirname "${out_file}")" 2>/dev/null || true
  python3 - "${out_file}" "${RUN_DIR}" "${total_s}" \
    "${DUR_COSMREG_INSTALL_S}" "${DUR_PRIME_RL_INSTALL_S}" "${DUR_MODEL_STAGING_S}" \
    "${DUR_PREFLIGHT3_S}" "${DUR_RL_WALL_S}" "${DUR_SHIFT_CHECK_S}" "${DUR_VERIFY_S}" \
    "${GPU_HOURLY_RATE_USD}" "${MAX_RUNTIME_SECONDS}" "${STEP1_START_DEADLINE_SECONDS}" <<'PYEOF' 2>/dev/null || true
import json, re, sys
from pathlib import Path

(
    out_file, run_dir_s, total_s,
    cosmreg_s, prime_s, stage_s, pre3_s, rl_s, shift_s, verify_s,
    rate_s, max_rt_s, step1_dl_s,
) = sys.argv[1:14]

def _opt_float(val: str):
    return float(val) if val != "" else None

def _parse_dur(raw: str) -> float:
    m = re.match(r"^(?:(\d+)m\s*)?([0-9]+(?:\.[0-9]+)?)s?$", raw.strip())
    if not m:
        return 0.0
    mins = int(m.group(1)) if m.group(1) else 0
    return round(mins * 60.0 + float(m.group(2)), 2)

run_dir = Path(run_dir_s)
vllm_ready_s = None
per_step_s = {}
attempts = sorted(
    run_dir.glob("logs/attempt_*"),
    key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else -1,
)
if attempts:
    latest = attempts[-1]
    orch_log = latest / "orchestrator.log"
    if orch_log.is_file():
        txt = orch_log.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"Policy inference pool ready after\s+((?:\d+m\s*)?[0-9]+(?:\.[0-9]+)?s?)", txt)
        if m:
            vllm_ready_s = _parse_dur(m.group(1))
    tr_log = latest / "trainer.log"
    if tr_log.is_file():
        txt = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", tr_log.read_text(encoding="utf-8", errors="replace"))
        for m in re.finditer(r"Step\s+(\d+)\s*\|\s*((?:\d+m\s*)?[0-9]+(?:\.[0-9]+)?)s?\s*\|", txt):
            per_step_s[m.group(1)] = _parse_dur(m.group(2))

metrics_p = run_dir / "monitors" / "file" / "metrics.jsonl"
if metrics_p.is_file():
    for line in metrics_p.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except Exception:
            continue
        if str(row.get("producer", "")).lower() in ("", "trainer", "rl_trainer"):
            if row.get("step") is not None and row.get("time/step") is not None:
                per_step_s[str(int(row["step"]))] = round(float(row["time/step"]), 2)

total_val = float(total_s)
rate_val = float(rate_s)
payload = {
    "total_wall_seconds": round(total_val, 1),
    "estimated_wall_cost_usd": round((total_val / 3600.0) * rate_val, 3),
    "gpu_hourly_rate_usd": rate_val,
    "max_runtime_seconds": int(max_rt_s),
    "step1_start_deadline_seconds": int(step1_dl_s),
    "phases_seconds": {
        "cosmreg_install": _opt_float(cosmreg_s),
        "prime_rl_install": _opt_float(prime_s),
        "model_staging": _opt_float(stage_s),
        "preflight_assertions": _opt_float(pre3_s),
        "rl_total_wall": _opt_float(rl_s),
        "vllm_ready_in_rl": vllm_ready_s,
        "gate2_vllm_shift_check": _opt_float(shift_s),
        "gate_verification": _opt_float(verify_s),
    },
    "per_step_seconds": per_step_s,
}
Path(out_file).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PYEOF
}

cleanup() {
  local exit_code=$?
  if [[ "${CLEANUP_RAN}" == "1" ]]; then
    return
  fi
  CLEANUP_RAN=1

  if [[ -n "${WATCHDOG_PID}" ]] && kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
    kill -TERM "${WATCHDOG_PID}" 2>/dev/null || true
    wait "${WATCHDOG_PID}" 2>/dev/null || true
  fi
  if [[ -n "${VRAM_MON_PID}" ]] && kill -0 "${VRAM_MON_PID}" 2>/dev/null; then
    kill "${VRAM_MON_PID}" 2>/dev/null || true
    wait "${VRAM_MON_PID}" 2>/dev/null || true
  fi
  if [[ -n "${STEP1_SNAP_PID}" ]] && kill -0 "${STEP1_SNAP_PID}" 2>/dev/null; then
    kill "${STEP1_SNAP_PID}" 2>/dev/null || true
    wait "${STEP1_SNAP_PID}" 2>/dev/null || true
  fi
  stop_adapter_watcher
  # Always persist newest LoRA adapter (NEVER 18 GB checkpoints) + compact logs/metrics/timings/traces
  if [[ -d "${WORKSPACE_ROOT}" ]]; then
    mkdir -p "${UPLOAD_DIR}" 2>/dev/null || true
    if [[ -d "${RUN_DIR}" ]]; then
      local trigger_name="crash"
      if [[ "${exit_code}" == "0" ]]; then
        trigger_name="exit_ok"
      fi
      persist_newest_adapter_to_workspace "${trigger_name}" "${RUN_DIR}"
      local latest_att
      latest_att="$(ls -dt "${RUN_DIR}"/logs/attempt_* 2>/dev/null | head -n 1 || true)"
      if [[ -n "${latest_att}" ]]; then
        for lf in trainer.log orchestrator.log inference.log router.log; do
          cp -f "${latest_att}/${lf}" "${UPLOAD_DIR}/${lf}" 2>/dev/null || true
        done
      fi
      cp -f "${RUN_DIR}/monitors/file/metrics.jsonl" "${UPLOAD_DIR}/metrics.jsonl" 2>/dev/null || true
      if [[ -f "${UPLOAD_DIR}/metrics.jsonl" ]]; then
        gzip -kf "${UPLOAD_DIR}/metrics.jsonl" 2>/dev/null || true
      fi
      cp -f "${SHIFT_JSON}" "${UPLOAD_DIR}/step1_vllm_shift.json" 2>/dev/null || true
      cp -f "${RL_LOG}" "${UPLOAD_DIR}/rl_launch.log" 2>/dev/null || true
      if [[ -d "${RUN_DIR}/monitors/file/traces/stream" && ! -f "${UPLOAD_DIR}/traces_all.jsonl.gz" && ! -f "${UPLOAD_DIR}/traces_all_part00.jsonl.gz" && -x "${PRIME_RL_DIR}/.venv/bin/python" ]]; then
        PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" "${PRIME_RL_DIR}/.venv/bin/python" -c "
from pathlib import Path
import verify_phase_d_dryrun5 as dr5
dr5.stage_all_traces_gzip(Path('${RUN_DIR}/monitors/file/traces/stream'), Path('${UPLOAD_DIR}'))
" 2>/dev/null || true
      fi
    fi
    write_timings_json "${TIMINGS_JSON}"
  fi
  echo "=== Final ${WORKSPACE_ROOT} & /dev/shm disk usage ==="
  df -h "${WORKSPACE_ROOT}" /dev/shm || true
  if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID}..."
    if command -v runpodctl >/dev/null 2>&1; then
      runpodctl stop pod "${RUNPOD_POD_ID}" || true
      echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (GPU compute billing paused), NOT terminated."
      echo "           After retrieving ${UPLOAD_DIR} and ${ADAPTER_SAVE_DIR}, click TERMINATE in the RunPod console to release storage."
    else
      echo "WARNING: runpodctl not found; please STOP/TERMINATE pod ${RUNPOD_POD_ID} manually!" >&2
    fi
  else
    echo "NOTE: AUTO_STOP_POD=${AUTO_STOP_POD} (RUNPOD_POD_ID='${RUNPOD_POD_ID:-unset}'). Remember to stop/terminate the pod manually."
  fi
  exit "${exit_code}"
}

start_watchdog() {
  # Launch 2-stage watchdog immediately so even a hung foreground trainer/engine cannot burn GPU hours:
  #   Stage A (minute 20 / STEP1_START_DEADLINE_SECONDS): abort & stop pod if trainer step 1 hasn't started.
  #   Stage B (MAX_RUNTIME_SECONDS: 41m for dryrun5, 150m for pilot30): hard spend cap.
  # Bash defers TERM traps until foreground commands exit, so the watchdog directly kills descendants +
  # the process group, persists the newest LoRA adapter (never 18 GB checkpoints), and calls runpodctl stop pod itself.
  if [[ "${MAX_RUNTIME_SECONDS}" -le 0 ]]; then
    return 0
  fi
  MAIN_PID="$$"
  MAIN_PGID="$(ps -o pgid= -p "${MAIN_PID}" 2>/dev/null | tr -d ' ' || true)"
  (
    exec 9>&- 2>/dev/null || true
    SLEEP_PID=""
    trap '[[ -n "${SLEEP_PID}" ]] && kill -TERM "${SLEEP_PID}" 2>/dev/null || true; exit 0' TERM INT

    _sleep_interruptible() {
      sleep "$1" &
      SLEEP_PID=$!
      wait "${SLEEP_PID}" || exit 0
      SLEEP_PID=""
    }

    _step1_started() {
      local cand att
      for cand in "${RUN_ROOT}/${RUN_NAME}"*; do
        [[ -d "${cand}" ]] || continue
        [[ -d "${cand}/broadcasts/step_1" ]] && return 0
        att="$(ls -dt "${cand}"/logs/attempt_* 2>/dev/null | head -n 1 || true)"
        if [[ -n "${att}" ]]; then
          if [[ -f "${att}/orchestrator.log" ]] && grep -qE 'Step[[:space:]]+1[[:space:]]*\|' "${att}/orchestrator.log" 2>/dev/null; then
            return 0
          fi
          if [[ -f "${att}/trainer.log" ]] && grep -qE 'Step[[:space:]]+1[[:space:]]*\|' "${att}/trainer.log" 2>/dev/null; then
            return 0
          fi
        fi
      done
      return 1
    }

    WD_REASON=""
    if [[ "${STEP1_START_DEADLINE_SECONDS}" -gt 0 && "${STEP1_START_DEADLINE_SECONDS}" -lt "${MAX_RUNTIME_SECONDS}" ]]; then
      _sleep_interruptible "${STEP1_START_DEADLINE_SECONDS}"
      if ! _step1_started; then
        WD_REASON="Step-1 start deadline (${STEP1_START_DEADLINE_SECONDS}s) exceeded — trainer step 1 has not started!"
      else
        echo "WATCHDOG: Trainer step 1 started before ${STEP1_START_DEADLINE_SECONDS}s deadline; continuing to hard cap (${MAX_RUNTIME_SECONDS}s)." >&2
        _sleep_interruptible $(( MAX_RUNTIME_SECONDS - STEP1_START_DEADLINE_SECONDS ))
        WD_REASON="Max-runtime watchdog (${MAX_RUNTIME_SECONDS}s) exceeded!"
      fi
    else
      _sleep_interruptible "${MAX_RUNTIME_SECONDS}"
      WD_REASON="Max-runtime watchdog (${MAX_RUNTIME_SECONDS}s) exceeded!"
    fi

    trap '' TERM INT HUP
    WD_PID="${BASHPID}"
    echo "ERROR: ${WD_REASON} Killing process group and stopping pod..." >&2

    _kill_descendants() {
      local sig="$1"
      local parent="$2"
      local child
      for child in $(ps -o pid= --ppid "${parent}" 2>/dev/null || true); do
        [[ "${child}" == "${WD_PID}" ]] && continue
        _kill_descendants "${sig}" "${child}"
        kill "-${sig}" "${child}" 2>/dev/null || true
      done
    }

    _kill_descendants TERM "${MAIN_PID}"
    if [[ -n "${MAIN_PGID}" && "${MAIN_PGID}" =~ ^[0-9]+$ && "${MAIN_PGID}" -gt 1 ]]; then
      kill -TERM -"${MAIN_PGID}" 2>/dev/null || true
    fi
    kill -TERM "${MAIN_PID}" 2>/dev/null || true
    sleep "${WATCHDOG_KILL_GRACE_SECONDS:-5}"
    _kill_descendants KILL "${MAIN_PID}"

    # Preserve newest LoRA adapter (NEVER 18 GB checkpoints) + compact logs/metrics/traces/timings before pod stop
    if [[ -d "${WORKSPACE_ROOT}" ]]; then
      mkdir -p "${UPLOAD_DIR}" 2>/dev/null || true
      wd_run="$(ls -dt "${RUN_ROOT}"/"${RUN_NAME}"* 2>/dev/null | head -n 1 || true)"
      if [[ -n "${wd_run}" && -d "${wd_run}" ]]; then
        persist_newest_adapter_to_workspace "watchdog" "${wd_run}"
        wd_att="$(ls -dt "${wd_run}"/logs/attempt_* 2>/dev/null | head -n 1 || true)"
        if [[ -n "${wd_att}" ]]; then
          for lf in trainer.log orchestrator.log inference.log router.log; do
            cp -f "${wd_att}/${lf}" "${UPLOAD_DIR}/${lf}" 2>/dev/null || true
          done
        fi
        cp -f "${wd_run}/monitors/file/metrics.jsonl" "${UPLOAD_DIR}/metrics.jsonl" 2>/dev/null || true
        if [[ -f "${UPLOAD_DIR}/metrics.jsonl" ]]; then
          gzip -kf "${UPLOAD_DIR}/metrics.jsonl" 2>/dev/null || true
        fi
        if [[ -d "${wd_run}/monitors/file/traces/stream" && -x "${PRIME_RL_DIR}/.venv/bin/python" ]]; then
          PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" timeout -k 5 60 "${PRIME_RL_DIR}/.venv/bin/python" -c "
from pathlib import Path
import verify_phase_d_dryrun5 as dr5
dr5.stage_all_traces_gzip(Path('${wd_run}/monitors/file/traces/stream'), Path('${UPLOAD_DIR}'))
" 2>/dev/null || true
        fi
      fi
      write_timings_json "${TIMINGS_JSON}"
    fi

    if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      echo "WATCHDOG: Calling runpodctl stop pod ${RUNPOD_POD_ID} directly..." >&2
      runpodctl stop pod "${RUNPOD_POD_ID}" || true
      echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (GPU compute billing paused), NOT terminated." >&2
    fi

    kill -KILL "${MAIN_PID}" 2>/dev/null || true
    if [[ -n "${MAIN_PGID}" && "${MAIN_PGID}" =~ ^[0-9]+$ && "${MAIN_PGID}" -gt 1 ]]; then
      kill -KILL -"${MAIN_PGID}" 2>/dev/null || true
    fi
  ) &
  WATCHDOG_PID=$!
}

# Allow local tests to source the real functions (watcher, watchdog, cleanup) without launching RunPod preflight
if [[ "${RUNPOD_PHASE_D_LIB_ONLY:-0}" == "1" ]]; then
  return 0 2>/dev/null || exit 0
fi

trap 'echo "Received termination signal; triggering cleanup..." >&2; exit 124' TERM INT
trap cleanup EXIT

# Prevent two copies of this launcher from colliding on /dev/shm or /root installs.
# On lock contention, disable AUTO_STOP_POD before exiting so the duplicate never stops the live run.
if command -v flock >/dev/null 2>&1; then
  exec 9>"${LOCK_FILE}"
  if ! flock -n 9; then
    echo "ERROR: Another instance of runpod_phase_d_grpo_dryrun5.sh (${RUN_MODE}) is already running (lock: ${LOCK_FILE}). Exiting duplicate without stopping pod." >&2
    AUTO_STOP_POD=0
    exit 1
  fi
fi

start_watchdog

echo "=== CosmReg-Gym Stage 3 Phase D — GRPO Launcher (RUN_MODE=${RUN_MODE}, max_steps=${EXPECTED_MAX_STEPS}) ==="
echo "cosmreg-gym commit=${REPO_COMMIT:-<UNSET>} (branch=${REPO_BRANCH}) | prime-rl commit=${PRIME_RL_COMMIT} | vLLM==${VLLM_VERSION}"
echo "MODEL_DIR=${MODEL_DIR} | RUN_DIR=${RUN_DIR} | ADAPTER_SAVE_DIR=${ADAPTER_SAVE_DIR} (steps=${ADAPTER_SAVE_STEPS:-none})"
echo "GPU_HOURLY_RATE_USD=${GPU_HOURLY_RATE_USD} | MAX_RUNTIME_SECONDS=${MAX_RUNTIME_SECONDS}s | STEP1_START_DEADLINE_SECONDS=${STEP1_START_DEADLINE_SECONDS}s | AUTO_STOP_POD=${AUTO_STOP_POD}"

# ---------------------------------------------------------------------------
# [0/5] Preflight checks BEFORE any install, clone, or model download
# ---------------------------------------------------------------------------
echo "[0/5] Running preflight checks (pinned REPO_COMMIT, 2 GPUs, driver/CUDA 13.0, nvcc/gcc, disk, sft_v3_step160_bf16 parity)..."
PREFLIGHT_FAIL=0

# 0. Confirm exact commit SHA pin (refuse floating branch tips unless explicitly overridden)
if [[ -z "${REPO_COMMIT}" ]]; then
  if [[ "${ALLOW_UNPINNED_BRANCH}" != "1" ]]; then
    echo "PREFLIGHT FAIL: REPO_COMMIT must be set to the exact launched commit SHA (do not track branch tip). Pass REPO_COMMIT=<sha>." >&2
    PREFLIGHT_FAIL=1
  else
    echo "  WARNING: ALLOW_UNPINNED_BRANCH=1 set; checking out branch ${REPO_BRANCH}."
  fi
elif [[ ! "${REPO_COMMIT}" =~ ^[0-9a-fA-F]{7,40}$ ]]; then
  echo "PREFLIGHT FAIL: REPO_COMMIT='${REPO_COMMIT}' is not a valid git commit SHA!" >&2
  PREFLIGHT_FAIL=1
else
  echo "  Pinned cosmreg-gym commit: ${REPO_COMMIT}"
fi

# 0a. Confirm >= 2 GPUs visible + driver/CUDA compatibility
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: nvidia-smi not found on PATH." >&2
  PREFLIGHT_FAIL=1
else
  GPU_LINES="$(nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true)"
  GPU_COUNT="$(printf '%s\n' "${GPU_LINES}" | grep -c '[^[:space:]]' || true)"
  echo "  Detected GPUs (${GPU_COUNT}, min ${MIN_GPUS}):"
  printf '%s\n' "${GPU_LINES}" | sed 's/^/    /'
  if [[ -z "${GPU_COUNT}" || "${GPU_COUNT}" -lt "${MIN_GPUS}" ]]; then
    echo "PREFLIGHT FAIL: Expected >= ${MIN_GPUS} visible GPUs for 2x H100 RL (1 infer + 1 train), found ${GPU_COUNT:-0}!" >&2
    PREFLIGHT_FAIL=1
  fi
  DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | tr -d ' ' || true)"
  CUDA_HEADER_VER="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
  echo "  Driver: ${DRIVER_VER:-unknown} | nvidia-smi CUDA Version: ${CUDA_HEADER_VER:-unknown}"
  DRIVER_MAJOR="${DRIVER_VER%%.*}"
  CUDA_MAJOR="${CUDA_HEADER_VER%%.*}"
  if [[ -z "${DRIVER_MAJOR}" || ! "${DRIVER_MAJOR}" =~ ^[0-9]+$ || "${DRIVER_MAJOR}" -lt "${MIN_DRIVER_MAJOR}" ]]; then
    echo "PREFLIGHT FAIL: NVIDIA driver '${DRIVER_VER:-missing}' < ${MIN_DRIVER_MAJOR}.x required for torch 2.14.0+cu130." >&2
    PREFLIGHT_FAIL=1
  fi
  if [[ -z "${CUDA_MAJOR}" || ! "${CUDA_MAJOR}" =~ ^[0-9]+$ || "${CUDA_MAJOR}" -lt "${MIN_CUDA_MAJOR}" ]]; then
    echo "PREFLIGHT FAIL: nvidia-smi CUDA Version '${CUDA_HEADER_VER:-missing}' < ${MIN_CUDA_MAJOR}.0 required for torch 2.14.0+cu130." >&2
    PREFLIGHT_FAIL=1
  fi
fi

# 0b. nvcc + gcc + g++ (mamba-ssm builds from source)
if [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: nvcc not found (required to build mamba-ssm from source). Use CUDA 13.2 PyTorch image." >&2
  PREFLIGHT_FAIL=1
else
  echo "  nvcc: $(command -v nvcc) ($(nvcc --version | tail -n 1 || true))"
fi
if ! command -v gcc >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: gcc/g++ not found (required to build mamba-ssm from source)." >&2
  PREFLIGHT_FAIL=1
else
  echo "  gcc:  $(gcc --version | head -n 1)"
fi

# 0c. Disk space on /root and /workspace
if [[ ! -d "/workspace" ]]; then
  echo "PREFLIGHT FAIL: /workspace does not exist (mount your RunPod Network Volume / Object Store at /workspace)." >&2
  PREFLIGHT_FAIL=1
else
  ROOT_FREE_GB="$(df -BG --output=avail /root | tail -n 1 | tr -dc '0-9')"
  WS_FREE_GB="$(df -BG --output=avail /workspace | tail -n 1 | tr -dc '0-9')"
  echo "  Disk free: /root=${ROOT_FREE_GB:-0} GiB (min ${MIN_ROOT_FREE_GB} GiB) | /workspace=${WS_FREE_GB:-0} GiB (min ${MIN_WORKSPACE_FREE_GB} GiB) | /dev/shm=${SHM_INIT_FREE_GB:-0} GiB"
  if [[ -z "${ROOT_FREE_GB}" || "${ROOT_FREE_GB}" -lt "${MIN_ROOT_FREE_GB}" ]]; then
    echo "PREFLIGHT FAIL: /root has ${ROOT_FREE_GB:-0} GiB free (< ${MIN_ROOT_FREE_GB} GiB; set Container Disk >= 80 GB)." >&2
    PREFLIGHT_FAIL=1
  fi
  if [[ -z "${WS_FREE_GB}" || "${WS_FREE_GB}" -lt "${MIN_WORKSPACE_FREE_GB}" ]]; then
    echo "PREFLIGHT FAIL: /workspace has ${WS_FREE_GB:-0} GiB free (< ${MIN_WORKSPACE_FREE_GB} GiB)." >&2
    PREFLIGHT_FAIL=1
  fi
fi

# 0d. Confirm /workspace/merged/sft_v3_step160_bf16 exists AND merge_parity_report.json passed == true
if [[ ! -f "${MODEL_DIR}/model.safetensors.index.json" ]]; then
  echo "PREFLIGHT FAIL: Missing ${MODEL_DIR}/model.safetensors.index.json!" >&2
  PREFLIGHT_FAIL=1
fi
if [[ ! -f "${MODEL_DIR}/merge_parity_report.json" ]]; then
  echo "PREFLIGHT FAIL: Missing ${MODEL_DIR}/merge_parity_report.json!" >&2
  PREFLIGHT_FAIL=1
else
  if ! python3 -c "
import json, sys
p = '${MODEL_DIR}/merge_parity_report.json'
r = json.loads(open(p, encoding='utf-8').read())
pg = r.get('parity_gate') or {}
if pg.get('passed') is not True:
    print(f'PREFLIGHT FAIL: {p} parity_gate.passed={pg.get(\"passed\")!r} (must be True)!', file=sys.stderr)
    sys.exit(1)
print(f'  Verified {p}: passed=True, merged_val_loss={pg.get(\"merged_val_loss\")}, penalty_ratio={pg.get(\"merge_penalty_ratio\")}')
"; then
    PREFLIGHT_FAIL=1
  fi
fi

# 0e. Collision guard on output directory and persisted adapter directory:
if [[ -e "${RUN_DIR}" ]]; then
  if compgen -G "${RUN_DIR}/checkpoints/step_*" >/dev/null 2>&1; then
    if [[ "${ALLOW_EXISTING_RUN_DIR}" != "1" ]]; then
      echo "PREFLIGHT FAIL: Target run dir '${RUN_DIR}' already contains checkpoints/step_*! Set RUN_NAME_OVERRIDE=... or ALLOW_EXISTING_RUN_DIR=1." >&2
      PREFLIGHT_FAIL=1
    fi
  else
    RUN_NAME="${RUN_NAME}-$(date -u +%Y%m%d_%H%M%S)"
    RUN_DIR="${RUN_ROOT}/${RUN_NAME}"
    RL_LOG="${PERSIST_RUN_ROOT}/${RUN_NAME}_rl.log"
    SHIFT_JSON="${RUN_DIR}/step1_vllm_shift.json"
    ADAPTER_SAVE_DIR="${WORKSPACE_ROOT}/adapters/${RUN_NAME}"
    echo "  NOTE: Prior 0-checkpoint run dir detected; switched to fresh RUN_NAME=${RUN_NAME} (RUN_DIR=${RUN_DIR}, ADAPTER_SAVE_DIR=${ADAPTER_SAVE_DIR})."
  fi
fi
if [[ -n "${ADAPTER_SAVE_STEPS}" && -f "${ADAPTER_SAVE_DIR}/adapter_manifest.json" && "${ALLOW_EXISTING_RUN_DIR}" != "1" ]]; then
  echo "PREFLIGHT FAIL: Adapter output dir '${ADAPTER_SAVE_DIR}' already contains adapter_manifest.json! Set RUN_NAME_OVERRIDE=... or ADAPTER_SAVE_DIR=... (or ALLOW_EXISTING_RUN_DIR=1)." >&2
  PREFLIGHT_FAIL=1
fi

if [[ "${PREFLIGHT_FAIL}" != "0" ]]; then
  echo "ERROR: Preflight failed before installing any packages. Aborting cleanly." >&2
  exit 1
fi
echo "Preflight PASSED."

mkdir -p "${HF_HOME}" "${PERSIST_RUN_ROOT}" "${RUN_ROOT}" "${UPLOAD_DIR}" "${ADAPTER_SAVE_DIR}"

# ---------------------------------------------------------------------------
# [1/5] Setup uv & cosmreg-gym (pinned to exact REPO_COMMIT)
# ---------------------------------------------------------------------------
T_P1_START="$(date +%s)"
echo "[1/5] Setting up uv & cosmreg-gym (${REPO_DIR} @ ${REPO_COMMIT:-${REPO_BRANCH}})..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [[ ! -d "${REPO_DIR}/.git" ]]; then
  git clone --branch "${REPO_BRANCH}" "${COSMREG_REPO}" "${REPO_DIR}"
else
  git -C "${REPO_DIR}" fetch origin "${REPO_BRANCH}"
fi
if [[ -n "${REPO_COMMIT}" ]]; then
  git -C "${REPO_DIR}" fetch origin "${REPO_COMMIT}" 2>/dev/null || git -C "${REPO_DIR}" fetch origin
  git -C "${REPO_DIR}" checkout --detach "${REPO_COMMIT}"
  ACTUAL_REPO_HEAD="$(git -C "${REPO_DIR}" rev-parse HEAD)"
  if [[ "${ACTUAL_REPO_HEAD}" != "${REPO_COMMIT}"* ]]; then
    echo "ERROR: cosmreg-gym HEAD '${ACTUAL_REPO_HEAD}' does not match pinned REPO_COMMIT '${REPO_COMMIT}'!" >&2
    exit 1
  fi
  echo "Verified pinned cosmreg-gym HEAD=${ACTUAL_REPO_HEAD}"
else
  git -C "${REPO_DIR}" checkout "${REPO_BRANCH}"
  git -C "${REPO_DIR}" reset --hard "origin/${REPO_BRANCH}"
  echo "Checked out cosmreg-gym HEAD=$(git -C "${REPO_DIR}" rev-parse HEAD)"
fi
if [[ "${SKIP_INSTALL}" == "1" && -x "${REPO_DIR}/.venv/bin/python" ]]; then
  echo "  SKIP_INSTALL=1: reusing existing ${REPO_DIR}/.venv."
else
  (cd "${REPO_DIR}" && uv sync)
  rm -rf "${UV_CACHE_DIR}"
fi
DUR_COSMREG_INSTALL_S="$(( $(date +%s) - T_P1_START ))"
echo "[TIMING] cosmreg-gym install: ${DUR_COSMREG_INSTALL_S}s"

# ---------------------------------------------------------------------------
# [2/5] Setup isolated prime-rl@ae84c92 (train + inference = vllm==0.35.0)
#       + editable cosmreg-gym & verifiers.v1 cosmreg_gym taskset
# ---------------------------------------------------------------------------
T_P2_START="$(date +%s)"
echo "[2/5] Setting up isolated prime-rl (${PRIME_RL_DIR} @ ${PRIME_RL_COMMIT}, --extra gpu --extra disagg)..."
if [[ ! -d "${PRIME_RL_DIR}/.git" ]]; then
  git clone "${PRIME_RL_REPO}" "${PRIME_RL_DIR}"
fi
if [[ "${SKIP_INSTALL}" != "1" ]]; then
  git -C "${PRIME_RL_DIR}" fetch --all --tags
  git -C "${PRIME_RL_DIR}" checkout "${PRIME_RL_COMMIT}"
fi

ACTUAL_PRIME_HEAD="$(git -C "${PRIME_RL_DIR}" rev-parse HEAD)"
if [[ "${ACTUAL_PRIME_HEAD}" != "${PRIME_RL_COMMIT}"* ]]; then
  echo "ERROR: prime-rl HEAD '${ACTUAL_PRIME_HEAD}' does not match pinned commit '${PRIME_RL_COMMIT}'!" >&2
  exit 1
fi
echo "Verified prime-rl HEAD=${ACTUAL_PRIME_HEAD}"

if [[ "${SKIP_INSTALL}" == "1" && -x "${PRIME_RL_DIR}/.venv/bin/rl" && -x "${PRIME_RL_DIR}/.venv/bin/vllm-router" ]]; then
  echo "  SKIP_INSTALL=1: reusing existing ${PRIME_RL_DIR}/.venv (already verified @ ${ACTUAL_PRIME_HEAD})."
else
  # Ensure ninja + MAX_JOBS are present so mamba-ssm compiles CUDA kernels in parallel (~2-3 min vs 15-20 min)
  if ! command -v ninja >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ninja-build || true
  fi
  CPU_CORES="$(nproc 2>/dev/null || echo 8)"
  if [[ "${CPU_CORES}" -gt 16 ]]; then
    CPU_CORES=16
  fi
  export MAX_JOBS="${MAX_JOBS:-${CPU_CORES}}"
  echo "  Build settings: ninja=$(command -v ninja || echo absent) | MAX_JOBS=${MAX_JOBS}"
  (
    cd "${PRIME_RL_DIR}"
    GIT_CONFIG_COUNT=1 \
    GIT_CONFIG_KEY_0="url.https://github.com/.insteadOf" \
    GIT_CONFIG_VALUE_0="git@github.com:" \
    git submodule update --init -- deps/verifiers deps/renderers deps/prime-envs deps/pydantic-config
    # `--extra disagg` provides the prebuilt `vllm-router` binary required by `prime-rl`'s
    # `components/router.py` (`os.execvp("vllm-router", ...)`) even in single-node RL mode.
    uv sync --extra gpu --extra flash-attn-3 --extra flash-attn --extra disagg
  )
  # Install current cosmreg + environments/cosmreg_gym editable (--no-deps preserves prime-rl's exact pins)
  uv pip install --python "${PRIME_RL_DIR}/.venv/bin/python" --no-deps -e "${REPO_DIR}" -e "${REPO_DIR}/environments/cosmreg_gym"
  rm -rf "${UV_CACHE_DIR}"
fi
DUR_PRIME_RL_INSTALL_S="$(( $(date +%s) - T_P2_START ))"
echo "[TIMING] prime-rl install: ${DUR_PRIME_RL_INSTALL_S}s"

# Stage MODEL_DIR onto RAM (/dev/shm) or local NVMe (/root) so trainer + vLLM don't both
# random-mmap 17.5 GiB over FUSE.GEESEFS (/workspace), which takes ~60 min instead of ~10s.
T_STAGE_START="$(date +%s)"
SERVED_MODEL_DIR="${MODEL_DIR}"
if [[ "${STAGE_MODEL_LOCAL}" == "1" && "${MODEL_DIR}" == /workspace/* ]]; then
  MODEL_BASENAME="$(basename "${MODEL_DIR}")"
  SHM_FREE_GB="$(df -BG --output=avail /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
  if [[ -n "${SHM_FREE_GB}" && "${SHM_FREE_GB}" -ge 25 ]]; then
    LOCAL_MODEL_DIR="/dev/shm/${MODEL_BASENAME}"
  else
    LOCAL_MODEL_DIR="/root/model_stage/${MODEL_BASENAME}"
  fi
  echo "Staging ${MODEL_DIR} -> ${LOCAL_MODEL_DIR} (parallel sequential copy to bypass FUSE mmap bottleneck)..."
  mkdir -p "${LOCAL_MODEL_DIR}"
  python3 -c "
import concurrent.futures, os, shutil, time
from pathlib import Path

src = Path('${MODEL_DIR}')
dst = Path('${LOCAL_MODEL_DIR}')
files = sorted(p for p in src.iterdir() if p.is_file())
t0 = time.monotonic()

def _copy_one(p: Path) -> tuple[str, int, bool]:
    out = dst / p.name
    sz = p.stat().st_size
    if out.is_file() and out.stat().st_size == sz:
        return (p.name, sz, False)
    tmp = dst / f'.{p.name}.{os.getpid()}.part'
    try:
        with open(p, 'rb', buffering=8 * 1024 * 1024) as fin, open(tmp, 'wb', buffering=8 * 1024 * 1024) as fout:
            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    assert out.stat().st_size == sz, f'Size mismatch for {p.name}: {out.stat().st_size} != {sz}'
    return (p.name, sz, True)

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    results = list(ex.map(_copy_one, files))

copied_bytes = sum(sz for _, sz, copied in results if copied)
total_bytes = sum(sz for _, sz, _ in results)
dt = max(time.monotonic() - t0, 1e-3)
print(f'Staged {len(results)} files ({total_bytes / 1e9:.2f} GB total, {copied_bytes / 1e9:.2f} GB copied) in {dt:.1f}s ({(copied_bytes / 1e6) / dt:.1f} MB/s) -> {dst}')
"
  SERVED_MODEL_DIR="${LOCAL_MODEL_DIR}"
fi
DUR_MODEL_STAGING_S="$(( $(date +%s) - T_STAGE_START ))"
echo "[TIMING] model staging: ${DUR_MODEL_STAGING_S}s | Effective SERVED_MODEL_DIR=${SERVED_MODEL_DIR}"

# ---------------------------------------------------------------------------
# [3/5] Pre-Launch Assertions: vllm==0.35.0, vllm-router, chat_template SHA,
#       exact CosmRegToolset == env.get_tool_definitions(), RLConfig schema,
#       seeds >= 4000 (no ood_test), and `rl --dry-run`
# ---------------------------------------------------------------------------
T_P3_START="$(date +%s)"
RL_TOML="${REPO_DIR}/${RL_TOML_REL}"
echo "[3/5] Verifying vllm==${VLLM_VERSION}, vllm-router, chat_template SHA, CosmRegToolset tool schemas, and RLConfig (${RL_TOML})..."
(
  export VIRTUAL_ENV="${PRIME_RL_DIR}/.venv"
  export PATH="${PRIME_RL_DIR}/.venv/bin:${PATH}"
  for bin_name in rl torchrun engine router vllm-router orchestrator env-worker-pool; do
    RESOLVED_BIN="$(command -v "${bin_name}" || true)"
    if [[ "${RESOLVED_BIN}" != "${PRIME_RL_DIR}/.venv/bin/${bin_name}" ]]; then
      echo "ERROR: ${bin_name} resolved to '${RESOLVED_BIN}', expected '${PRIME_RL_DIR}/.venv/bin/${bin_name}'!" >&2
      exit 1
    fi
  done
  "${PRIME_RL_DIR}/.venv/bin/vllm-router" --help >/dev/null
  "${PRIME_RL_DIR}/.venv/bin/router" --help >/dev/null
  echo "Verified all prime-rl + vllm-router binaries resolve and run inside ${PRIME_RL_DIR}/.venv/bin."
)
PYTHONPATH="${REPO_DIR}/scripts" "${PRIME_RL_DIR}/.venv/bin/python" -c "
import asyncio, hashlib, json, sys
from pathlib import Path
import torch, transformers, vllm
from transformers import AutoTokenizer
from pydantic_config import cli
from prime_rl.configs.entrypoints.rl import RLConfig
import verifiers.v1 as vf
from verifiers.v1.utils.loaders import import_taskset
from cosmreg_gym.taskset import CosmRegTaskset, CosmRegTasksetConfig
from cosmreg_gym.toolset import CosmRegToolset, build_episode_env
import merge_and_verify_lora as mvl
import verify_phase_d_preflight as pf

assert vllm.__version__ == '${VLLM_VERSION}', f'Expected vllm==${VLLM_VERSION}, got {vllm.__version__}'
assert transformers.__version__ == '${TRANSFORMERS_VERSION}', f'Expected transformers==${TRANSFORMERS_VERSION}, got {transformers.__version__}'
print(f'Pinned stack OK: torch={torch.__version__}, transformers={transformers.__version__}, vllm={vllm.__version__}')

# 1. Assert Phase B chat_template SHA-256 and generation_config parity on SERVED_MODEL_DIR
merged_dir = Path('${SERVED_MODEL_DIR}')
tok = AutoTokenizer.from_pretrained(str(merged_dir))
actual_sha = hashlib.sha256((tok.chat_template or '').encode('utf-8')).hexdigest()
base_gen_path = mvl.resolve_base_generation_config_path('Qwen/Qwen3.5-9B')
parity = mvl.verify_serving_parity_assets(
    merged_dir=merged_dir,
    base_generation_config_path=base_gen_path,
    actual_chat_template_sha=actual_sha,
    expected_chat_template_sha='${EXPECTED_CHAT_TEMPLATE_SHA256}',
)
print('Verified serving parity assets:', json.dumps(parity))

# 2. Assert verifiers.v1 discovers cosmreg-gym AND CosmRegToolset advertised tools == env.get_tool_definitions()
ts_cls = import_taskset('cosmreg-gym')
print('Verified verifiers.v1 taskset plugin:', ts_cls)

async def _verify_tool_schemas() -> None:
    ts = CosmRegTaskset(
        CosmRegTasksetConfig(
            suite='procedural',
            split='train',
            difficulty='messy_compound',
            regulation_mode='raw_statute',
            max_schema_retries=1,
            start_index=4000,
            num_examples=1,
        )
    )
    task = next(iter(ts.load()))
    toolset = CosmRegToolset(vf.ToolsetConfig())
    await toolset.setup_task(task.data)
    mcp_tools = await toolset.list_tools()
    advertised = [
        {
            'name': t.name,
            'description': t.description or '',
            'parameters': t.input_schema,
        }
        for t in mcp_tools
    ]
    env, _, _, _ = build_episode_env(task.data)
    expected = env.get_tool_definitions()
    assert advertised == expected, (
        f'CosmRegToolset advertised tools != env.get_tool_definitions()! '
        f'advertised_names={[t[\"name\"] for t in advertised]}, expected_names={[t[\"name\"] for t in expected]}'
    )
    submit_spec = next(t for t in advertised if t['name'] == 'submit_audit')
    submit_len = len(json.dumps(submit_spec))
    assert submit_len >= 3500, f'submit_audit tool schema unexpectedly stripped ({submit_len} chars)!'
    print(f'Verified CosmRegToolset tool schemas == env.get_tool_definitions() ({len(advertised)} tools; submit_audit={submit_len} chars).')

asyncio.run(_verify_tool_schemas())

# 3. Parse RLConfig under prime-rl@ae84c92 schema & enforce strict GRPO invariants
import cosmreg
assert cosmreg.__version__ == '${EXPECTED_COSMREG_VERSION}', f'Expected cosmreg==${EXPECTED_COSMREG_VERSION}, got {cosmreg.__version__}'
toml_path = Path('${RL_TOML}')
assert toml_path.is_file(), f'Missing RL TOML: {toml_path}'
sys.argv = ['rl', '@', str(toml_path), '--output-dir', '${RUN_ROOT}', '--model.name', '${SERVED_MODEL_DIR}', '--run.name', '${RUN_NAME}', '--no-dashboard']
rc = cli(RLConfig)
assert rc.mode == 'rl', f'Expected mode=rl, got {rc.mode}'
assert rc.max_steps == int('${EXPECTED_MAX_STEPS}'), f'Expected max_steps=${EXPECTED_MAX_STEPS} for RUN_MODE=${RUN_MODE}, got {rc.max_steps}'
assert rc.orchestrator.batch_size == 32, f'Expected batch_size=32, got {rc.orchestrator.batch_size}'
assert rc.orchestrator.train.group_size == 8, f'Expected group_size=8, got {rc.orchestrator.train.group_size}'
assert rc.orchestrator.max_staleness == 1, f'Expected max_staleness=1, got {rc.orchestrator.max_staleness}'
assert rc.orchestrator.concurrency.max_inflight == 64, f'Expected max_inflight=64, got {rc.orchestrator.concurrency.max_inflight}'
assert abs(float(rc.trainer.optim.lr) - 2e-5) < 1e-12, f'Expected lr=2e-5, got {rc.trainer.optim.lr}'
assert rc.ckpt is not None and rc.ckpt.keep_last == 1, f'Expected ckpt.keep_last=1, got {rc.ckpt}'
assert rc.model.name == '${SERVED_MODEL_DIR}', f'Expected model.name=${SERVED_MODEL_DIR}, got {rc.model.name}'
assert str(rc.output_dir) == '${RUN_ROOT}', f'Expected output_dir=${RUN_ROOT}, got {rc.output_dir}'
assert str(rc.run_dir) == '${RUN_DIR}', f'Expected run_dir=${RUN_DIR}, got {rc.run_dir}'
assert rc.deployment.gpus_per_node == 2 and rc.deployment.num_train_gpus == 1 and rc.deployment.num_infer_gpus == 1
assert rc.trainer.model.compile is None, f'Expected compile=None, got {rc.trainer.model.compile!r}'
assert rc.trainer.model.lora is not None and rc.trainer.model.lora.merge_for_inference is False
assert rc.weight_broadcast.type == 'filesystem'
assert not rc.orchestrator.eval, 'GRPO training config must not run evals (no ood_test)!'
# 4. Assert prime-rl's own validate_run_dir accepts rc.run_dir before launching [4/5]
if '${ALLOW_EXISTING_RUN_DIR}' != '1':
    from prime_rl.utils.pathing import validate_run_dir
    validate_run_dir(
        rc.run_dir,
        output_dir=rc.output_dir,
        resuming=False,
        clean=False,
    )
# 5. Verify router_command resolves cleanly against our actual RouterConfig
from prime_rl.components.router import router_command
router_cfg = rc.router_config()
assert router_cfg is not None
rcmd = router_command(router_cfg)
assert rcmd[0] == 'vllm-router', f'Unexpected router binary: {rcmd}'
print('Verified prime-rl validate_run_dir + router_command:', rcmd)
src = rc.orchestrator.train.source[0]
ts_cfg = src.env.taskset
assert ts_cfg.split == 'train', f'Expected split=train (no ood_test), got {ts_cfg.split}'
assert ts_cfg.difficulty == 'messy_compound'
assert ts_cfg.start_index >= 4000, f'Expected start_index>=4000, got {ts_cfg.start_index}'
rl_seed_set = set(range(ts_cfg.start_index, ts_cfg.start_index + ts_cfg.num_examples))
disjoint = pf.assert_sft_rl_seed_disjointness(
    sft_train_seeds=range(pf.SFT_TRAIN_MAX_SEED + 1),
    sft_val_seeds=range(pf.SFT_VAL50_SEED_MIN, pf.SFT_VAL50_SEED_MAX + 1),
    rl_train_seeds=range(ts_cfg.start_index, ts_cfg.start_index + ts_cfg.num_examples),
)
assert not (set(range(3000, 3030)) & rl_seed_set), 'RL train seeds must be disjoint from fresh train30 (3000..3029)!'
assert not (set(range(5000, 5200)) & rl_seed_set), 'RL train seeds must be disjoint from pilot eval seeds (5000..5199)!'
inf_cfg = rc.resolved_inference()
print('Resolved RLConfig verified:', json.dumps({
    'cosmreg_version': cosmreg.__version__,
    'run_mode': '${RUN_MODE}',
    'run_name': rc.run.name,
    'run_dir': str(rc.run_dir),
    'model_name': rc.model.name,
    'max_steps': rc.max_steps,
    'ckpt_keep_last': rc.ckpt.keep_last,
    'seq_len': rc.seq_len,
    'batch_size': rc.orchestrator.batch_size,
    'group_size': rc.orchestrator.train.group_size,
    'max_inflight': rc.orchestrator.concurrency.max_inflight,
    'max_staleness': rc.orchestrator.max_staleness,
    'strict_staleness': rc.orchestrator.strict_staleness,
    'lr': rc.trainer.optim.lr,
    'loss': rc.trainer.loss.type,
    'seed_start': ts_cfg.start_index,
    'num_examples': ts_cfg.num_examples,
    'split': ts_cfg.split,
    'infer_enable_lora': inf_cfg.vllm.enable_lora,
    'adapter_save_dir': '${ADAPTER_SAVE_DIR}',
    'adapter_save_steps': '${ADAPTER_SAVE_STEPS}',
    'disjoint': disjoint,
}, indent=2))
"

# Exercise full `rl --dry-run` config materialization into /tmp (zero impact on /workspace)
TMP_RL_DRY="$(mktemp -d /tmp/rl_dryrun_preflight.XXXXXX)"
(
  cd "${PRIME_RL_DIR}"
  export VIRTUAL_ENV="${PRIME_RL_DIR}/.venv"
  export PATH="${PRIME_RL_DIR}/.venv/bin:${PATH}"
  "${PRIME_RL_DIR}/.venv/bin/rl" @ "${RL_TOML}" --model.name "${SERVED_MODEL_DIR}" --output-dir "${TMP_RL_DRY}" --run.name drycheck --no-dashboard --dry-run
)
rm -rf "${TMP_RL_DRY}"
DUR_PREFLIGHT3_S="$(( $(date +%s) - T_P3_START ))"
echo "[TIMING] preflight assertions + rl --dry-run: ${DUR_PREFLIGHT3_S}s"

# ---------------------------------------------------------------------------
# [4/5] Launch GRPO Training + VRAM Monitor + Live Adapter Persister
# ---------------------------------------------------------------------------
T_P4_START="$(date +%s)"
echo "[4/5] Launching prime-rl GRPO (${RUN_MODE}, max_steps=${EXPECTED_MAX_STEPS}, toml=${RL_TOML}, output_dir=${RUN_ROOT}, model=${SERVED_MODEL_DIR}, run.name=${RUN_NAME}) -> ${RL_LOG}..."
rm -f "${VRAM_LOG}"
(
  exec 9>&- 2>/dev/null || true
  while true; do
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits >> "${VRAM_LOG}" 2>/dev/null || true
    sleep 2
  done
) &
VRAM_MON_PID=$!

# Snapshot native `broadcasts/step_1` (170 MB PEFT adapter) in RAM as soon as `.finished` appears,
# before `WeightSender._clean` deletes it at step 3, so Gate 2 can test the exact broadcast bytes.
SAVED_STEP1_BROADCAST_DIR="${RUN_DIR}/saved_step1_broadcast"
(
  exec 9>&- 2>/dev/null || true
  while true; do
    if [[ -f "${RUN_DIR}/broadcasts/step_1/.finished" && -f "${RUN_DIR}/broadcasts/step_1/adapter_model.safetensors" ]]; then
      mkdir -p "${SAVED_STEP1_BROADCAST_DIR}"
      cp -f "${RUN_DIR}/broadcasts/step_1/adapter_model.safetensors" "${SAVED_STEP1_BROADCAST_DIR}/adapter_model.safetensors" 2>/dev/null || true
      cp -f "${RUN_DIR}/broadcasts/step_1/adapter_config.json" "${SAVED_STEP1_BROADCAST_DIR}/adapter_config.json" 2>/dev/null || true
      break
    fi
    sleep 1
  done
) &
STEP1_SNAP_PID=$!

# Live LoRA adapter watcher: copies target steps (e.g., 10, 20, 30) to /workspace immediately
# upon `.finished` and verifies exact byte size + SHA-256 (never copies 18 GB checkpoints/).
start_adapter_watcher

RL_RC=0
(
  exec 9>&- 2>/dev/null || true
  cd "${PRIME_RL_DIR}"
  export VIRTUAL_ENV="${PRIME_RL_DIR}/.venv"
  export PATH="${PRIME_RL_DIR}/.venv/bin:${PATH}"
  for bin_name in rl torchrun engine router vllm-router orchestrator env-worker-pool; do
    RESOLVED_BIN="$(command -v "${bin_name}")"
    if [[ "${RESOLVED_BIN}" != "${PRIME_RL_DIR}/.venv/bin/${bin_name}" ]]; then
      echo "ERROR: ${bin_name} resolved to '${RESOLVED_BIN}', expected '${PRIME_RL_DIR}/.venv/bin/${bin_name}'!" >&2
      exit 1
    fi
  done
  echo "Verified all prime-rl + vllm-router CLI binaries resolve inside ${PRIME_RL_DIR}/.venv/bin."
  RL_EXTRA_ARGS=()
  if [[ "${ALLOW_EXISTING_RUN_DIR}" == "1" ]]; then
    RL_EXTRA_ARGS+=(--clean)
  fi
  set +e
  "${PRIME_RL_DIR}/.venv/bin/rl" @ "${RL_TOML}" --output-dir "${RUN_ROOT}" --model.name "${SERVED_MODEL_DIR}" --run.name "${RUN_NAME}" --no-dashboard "${RL_EXTRA_ARGS[@]}" 2>&1 | tee "${RL_LOG}"
  exit "${PIPESTATUS[0]}"
) || RL_RC=$?

DUR_RL_WALL_S="$(( $(date +%s) - T_P4_START ))"
echo "[TIMING] prime-rl ${RUN_MODE} (${EXPECTED_MAX_STEPS}-step) wall time: ${DUR_RL_WALL_S}s (exit=${RL_RC})"

if [[ -n "${VRAM_MON_PID}" ]] && kill -0 "${VRAM_MON_PID}" 2>/dev/null; then
  kill "${VRAM_MON_PID}" 2>/dev/null || true
  wait "${VRAM_MON_PID}" 2>/dev/null || true
  VRAM_MON_PID=""
fi
if [[ -n "${STEP1_SNAP_PID}" ]] && kill -0 "${STEP1_SNAP_PID}" 2>/dev/null; then
  kill "${STEP1_SNAP_PID}" 2>/dev/null || true
  wait "${STEP1_SNAP_PID}" 2>/dev/null || true
  STEP1_SNAP_PID=""
fi
stop_adapter_watcher

# Synchronous post-RL adapter sweep before any post-run GPU steps (saves final step_30 or newest on crash)
if [[ "${RL_RC}" == "0" ]]; then
  persist_newest_adapter_to_workspace "post_run_final" "${RUN_DIR}"
else
  persist_newest_adapter_to_workspace "crash" "${RUN_DIR}"
fi

echo "=== prime-rl ${RUN_MODE} exited with code ${RL_RC} ==="
LATEST_ATTEMPT="$(ls -dt "${RUN_DIR}"/logs/attempt_* 2>/dev/null | head -n 1 || true)"
if [[ -n "${LATEST_ATTEMPT}" ]]; then
  echo "Attempt log dir: ${LATEST_ATTEMPT}"
  for lf in trainer.log orchestrator.log inference.log router.log; do
    if [[ -f "${LATEST_ATTEMPT}/${lf}" ]]; then
      echo "--- Tail of ${lf} ---"
      if [[ "${RL_RC}" != "0" ]]; then
        tail -n 60 "${LATEST_ATTEMPT}/${lf}" || true
      else
        tail -n 20 "${LATEST_ATTEMPT}/${lf}" || true
      fi
    fi
  done
fi

if [[ "${RL_RC}" != "0" ]]; then
  echo "ERROR: prime-rl ${RUN_MODE} GRPO run failed (exit=${RL_RC})." >&2
  exit "${RL_RC}"
fi

# Verify all required LoRA adapters (e.g. 10, 20, 30) exist and pass SHA-256 verification on /workspace
ADAPTER_VERIFY_RC=0
if [[ -n "${ADAPTER_SAVE_STEPS}" && -n "${ADAPTER_SAVE_DIR}" ]]; then
  ADAPTER_HELPER="$(resolve_adapter_helper)"
  echo "Verifying persisted LoRA adapters (${ADAPTER_SAVE_STEPS}) in ${ADAPTER_SAVE_DIR}..."
  python3 "${ADAPTER_HELPER}" verify \
    --dest-dir "${ADAPTER_SAVE_DIR}" \
    --required-steps "${ADAPTER_SAVE_STEPS}" || ADAPTER_VERIFY_RC=$?
  ls -lh "${ADAPTER_SAVE_DIR}" "${ADAPTER_SAVE_DIR}"/step_* 2>/dev/null || true
fi

# Give GPU processes a few seconds to release memory before live Gate 2 vLLM shift check
sleep 5

# ---------------------------------------------------------------------------
# [5/5] Gate 2 Live vLLM Shift Check + Full 5-Gate Report + Compact Artifact Staging
# ---------------------------------------------------------------------------
echo "[5/5] Running Gate 2 live vLLM==${VLLM_VERSION} step_1 (& latest broadcast) logprob shift check & all 5 Part C gates..."
T_SHIFT_START="$(date +%s)"
STEP1_BROADCAST_DIR="${SAVED_STEP1_BROADCAST_DIR}"
if [[ ! -f "${STEP1_BROADCAST_DIR}/adapter_model.safetensors" ]]; then
  STEP1_BROADCAST_DIR="${RUN_DIR}/broadcasts/step_1"
fi
STEP1_CKPT_DIR="${RUN_DIR}/checkpoints/step_1"
LATEST_BROADCAST_DIR="$(ls -d "${RUN_DIR}"/broadcasts/step_* 2>/dev/null | sort -V | tail -n 1 || true)"
TRACES_STREAM_DIR="${RUN_DIR}/monitors/file/traces/stream"
SHIFT_ARGS=()
SHIFT_CMD_ARGS=(
  --base-model "${SERVED_MODEL_DIR}"
  --traces-path "${TRACES_STREAM_DIR}"
  --out-json "${SHIFT_JSON}"
  --num-rollouts 2
  --max-model-len 32768
)
if [[ -f "${STEP1_BROADCAST_DIR}/adapter_model.safetensors" ]]; then
  SHIFT_CMD_ARGS+=(--adapter-dir "${STEP1_BROADCAST_DIR}")
fi
if [[ -f "${STEP1_CKPT_DIR}/trainer/mapping.json" ]]; then
  SHIFT_CMD_ARGS+=(--step1-ckpt-dir "${STEP1_CKPT_DIR}")
fi
if [[ -n "${LATEST_BROADCAST_DIR}" && -f "${LATEST_BROADCAST_DIR}/adapter_model.safetensors" ]]; then
  SHIFT_CMD_ARGS+=(--latest-broadcast-dir "${LATEST_BROADCAST_DIR}")
fi
echo "Gate 2 shift check inputs: step1_bcast=${STEP1_BROADCAST_DIR} | step1_ckpt=${STEP1_CKPT_DIR} | latest_bcast=${LATEST_BROADCAST_DIR:-none}"
if [[ -f "${STEP1_BROADCAST_DIR}/adapter_model.safetensors" || -f "${STEP1_CKPT_DIR}/trainer/mapping.json" || ( -n "${LATEST_BROADCAST_DIR}" && -f "${LATEST_BROADCAST_DIR}/adapter_model.safetensors" ) ]]; then
  if CUDA_VISIBLE_DEVICES=0 PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" \
    "${PRIME_RL_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/verify_phase_d_dryrun5.py" vllm-shift-check \
      "${SHIFT_CMD_ARGS[@]}"; then
    SHIFT_ARGS=(--vllm-shift-json "${SHIFT_JSON}")
  else
    echo "WARNING: vllm-shift-check exited non-zero; Gate 2 will fail cleanly when assembling report." >&2
  fi
else
  echo "WARNING: Neither step_1 checkpoint/broadcast nor any surviving broadcast adapter was found!" >&2
fi
DUR_SHIFT_CHECK_S="$(( $(date +%s) - T_SHIFT_START ))"
echo "[TIMING] Gate 2 vLLM shift check: ${DUR_SHIFT_CHECK_S}s"

T_VERIFY_START="$(date +%s)"
VERIFY_RC=0
PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" \
  "${PRIME_RL_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/verify_phase_d_dryrun5.py" \
    --run-dir "${RUN_DIR}" \
    --vram-log "${VRAM_LOG}" \
    --gpu-hourly-rate-usd "${GPU_HOURLY_RATE_USD}" \
    --out-json "${REPORT_JSON}" \
    "${SHIFT_ARGS[@]}" || VERIFY_RC=$?
DUR_VERIFY_S="$(( $(date +%s) - T_VERIFY_START ))"
echo "[TIMING] 5-gate verification: ${DUR_VERIFY_S}s"

# Stage ALL traces + compact (<10 MB each) artifacts for upload/offline re-scoring (NEVER 18 GB checkpoints)
echo "Staging ALL traces and compact artifacts into ${UPLOAD_DIR}..."
REPORT_BASENAME="$(basename "${REPORT_JSON}")"
cp -f "${REPORT_JSON}" "${UPLOAD_DIR}/${REPORT_BASENAME}" 2>/dev/null || true
cp -f "${SHIFT_JSON}" "${UPLOAD_DIR}/step1_vllm_shift.json" 2>/dev/null || true
cp -f "${RUN_DIR}/monitors/file/metrics.jsonl" "${UPLOAD_DIR}/metrics.jsonl" 2>/dev/null || true
if [[ -f "${UPLOAD_DIR}/metrics.jsonl" ]]; then
  gzip -kf "${UPLOAD_DIR}/metrics.jsonl" 2>/dev/null || true
fi
cp -f "${RL_LOG}" "${UPLOAD_DIR}/rl_launch.log" 2>/dev/null || true
if [[ -f "${ADAPTER_SAVE_DIR}/adapter_manifest.json" ]]; then
  cp -f "${ADAPTER_SAVE_DIR}/adapter_manifest.json" "${UPLOAD_DIR}/adapter_manifest.json" 2>/dev/null || true
fi
if [[ -n "${LATEST_ATTEMPT}" ]]; then
  cp -f "${LATEST_ATTEMPT}/trainer.log" "${UPLOAD_DIR}/trainer.log" 2>/dev/null || true
  cp -f "${LATEST_ATTEMPT}/orchestrator.log" "${UPLOAD_DIR}/orchestrator.log" 2>/dev/null || true
  cp -f "${LATEST_ATTEMPT}/inference.log" "${UPLOAD_DIR}/inference.log" 2>/dev/null || true
  cp -f "${LATEST_ATTEMPT}/router.log" "${UPLOAD_DIR}/router.log" 2>/dev/null || true
fi
PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" "${PRIME_RL_DIR}/.venv/bin/python" -c "
import json
from pathlib import Path
import verify_phase_d_dryrun5 as dr5
meta = dr5.stage_all_traces_gzip(Path('${TRACES_STREAM_DIR}'), Path('${UPLOAD_DIR}'))
print('Staged ALL traces for offline re-scoring:', json.dumps(meta, indent=2))
" || true

write_timings_json "${TIMINGS_JSON}"
echo "=== Phase Timings (${TIMINGS_JSON}) ==="
cat "${TIMINGS_JSON}" || true

echo "=== Phase D GRPO (${RUN_MODE}) Upload Artifacts (${UPLOAD_DIR}) ==="
ls -lh "${UPLOAD_DIR}" || true
if [[ -d "${ADAPTER_SAVE_DIR}" ]]; then
  echo "=== Persisted LoRA Adapters (${ADAPTER_SAVE_DIR}) ==="
  ls -lh "${ADAPTER_SAVE_DIR}" "${ADAPTER_SAVE_DIR}"/step_* 2>/dev/null || true
fi

if [[ "${ADAPTER_VERIFY_RC}" != "0" ]]; then
  echo "ERROR: Required LoRA adapter persistence/SHA-256 verification FAILED (exit=${ADAPTER_VERIFY_RC})!" >&2
  exit "${ADAPTER_VERIFY_RC}"
fi
if [[ "${VERIFY_RC}" != "0" ]]; then
  echo "ERROR: One or more Part C gates FAILED (verify exit=${VERIFY_RC}). Inspect ${REPORT_JSON}." >&2
  exit "${VERIFY_RC}"
fi
echo "=== Phase D GRPO (${RUN_MODE}) COMPLETE — ALL GATES & ADAPTER SHA-256 VERIFICATIONS PASSED! ==="
