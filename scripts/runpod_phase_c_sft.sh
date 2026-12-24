#!/usr/bin/env bash
# CosmReg-Gym Stage 3 (Phase C) — Pinned RunPod LoRA SFT + Merge Parity + vLLM Eval Runner
#
# Key guarantees verified against PrimeIntellect-ai/prime-rl@ae84c92:
# - Supports DATASET_VERSION=v1 (default for legacy parity) and DATASET_VERSION=v2 (--dataset-version v2):
#     * v2 exports with `--dataset-version v2` and asserts exact pinned v2 SHA-256 hashes.
#     * v2 uses `configs/stage3/sft_warmstart_qwen3_5_9b_runpod_lora_v2.toml` (`compile = "None"`).
#     * v2 uses `data_rl/stage3/sft_qwen35_reasoning_v2/validation.jsonl` for merge parity.
#     * v2 writes strictly to separate run, merged, and results dirs all containing "v2", and aborts
#       immediately if any target dir already exists unless resuming a v2 run (RESUME_V2=1 / RESUME_RUN_DIR).
#     * v2 refuses any `rm -rf` on a path that does not contain "v2" (via `safe_rm_rf`).
#     * v2 logs `df -h /workspace` before training, parses the TOML under prime-rl's real `SFTConfig`
#       schema, prints resolved TOML + dataset SHA-256 + run name + all output dirs, and aborts before
#       training if ANY path/hash/config field points at v1.
#     * v2 gates BOTH merges (`step_80` and `step_160`), evaluates `step_160` ONLY on `val` (`k=4`)
#       plus disjoint `train` seeds `3000..3029` (`k=4`), and leaves `step_80` merged/verified for
#       optional fallback eval (`EVAL_STEPS=80 RESUME_RUN_DIR=...`) only if `step_160` regresses.
#     * v2 full mode defaults to `MAX_RUNTIME_SECONDS=14400` (4.0h watchdog, ~$15 spend cap) and
#       `AUTO_STOP_POD=1`.
# - Preflight checks BEFORE any install/download:
#     1. nvidia-smi GPU & driver version vs. torch 2.14.0+cu130 (CUDA >= 13.0 / driver >= 580)
#     2. nvcc + gcc/g++ present (mamba-ssm builds from source during uv sync --extra train)
#     3. Free disk space on /root (>= 50 GiB) and /workspace (>= 30 GiB smoke / >= 60 GiB full)
#     4. v2 path/collision guards (before any package install or GPU spend)
# - Max-runtime watchdog kills descendants + process group and directly calls runpodctl stop pod.
# - Cleanup stops the RunPod pod (compute billing paused) and prints explicitly that the pod is
#   STOPPED, NOT terminated.
#
# Usage on a fresh RunPod 1x H100 80GB pod (CUDA 13.2 PyTorch template, Object Store at /workspace):
#   # Full 160-step SFT v2 + step_80 & step_160 merge gates + step_160 val k=4 & train 3000..3029 k=4:
#   nohup bash -c 'curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/<COMMIT_SHA>/scripts/runpod_phase_c_sft.sh | MODE=full DATASET_VERSION=v2 bash' > /workspace/phase_c_v2_full.log 2>&1 &
#   tail -f /workspace/phase_c_v2_full.log

set -euo pipefail

MODE="${MODE:-smoke}"
DATASET_VERSION="${DATASET_VERSION:-v1}"
RESUME_V2="${RESUME_V2:-0}"
RESUME_V3="${RESUME_V3:-0}"
EVAL_ONLY_RESUME="${EVAL_ONLY_RESUME:-0}"
REQUIRE_RESUME_VAL_LINES="${REQUIRE_RESUME_VAL_LINES:-0}"
EVAL_STEPS="${EVAL_STEPS:-}"
RUN_TRAIN30_EVAL="${RUN_TRAIN30_EVAL:-}"
FORCE_REMERGE="${FORCE_REMERGE:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:?--mode requires 'smoke' or 'full'}"
      shift 2
      ;;
    --mode=*)
      MODE="${1#--mode=}"
      shift
      ;;
    --dataset-version)
      DATASET_VERSION="${2:?--dataset-version requires 'v1', 'v2', or 'v3'}"
      shift 2
      ;;
    --dataset-version=*)
      DATASET_VERSION="${1#--dataset-version=}"
      shift
      ;;
    --resume-v2)
      RESUME_V2="1"
      shift
      ;;
    --resume-v3)
      RESUME_V3="1"
      shift
      ;;
    --eval-only-resume)
      EVAL_ONLY_RESUME="1"
      shift
      ;;
    --eval-steps)
      EVAL_STEPS="${2:?--eval-steps requires step numbers (e.g. '160' or '80 160')}"
      shift 2
      ;;
    --eval-steps=*)
      EVAL_STEPS="${1#--eval-steps=}"
      shift
      ;;
    *)
      echo "ERROR: Unknown argument: $1 (expected --mode smoke|full --dataset-version v1|v2|v3 [--resume-v2|--resume-v3] [--eval-only-resume] [--eval-steps ...])" >&2
      exit 2
      ;;
  esac
done

if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "ERROR: Invalid MODE='${MODE}' (expected 'smoke' or 'full')." >&2
  exit 2
fi
if [[ "${DATASET_VERSION}" != "v1" && "${DATASET_VERSION}" != "v2" && "${DATASET_VERSION}" != "v3" ]]; then
  echo "ERROR: Invalid DATASET_VERSION='${DATASET_VERSION}' (expected 'v1', 'v2', or 'v3')." >&2
  exit 2
fi
if [[ "${DATASET_VERSION}" != "v1" && "${MODE}" == "smoke" ]]; then
  echo "ERROR: MODE=smoke is not defined for DATASET_VERSION=${DATASET_VERSION} (smoke2 TOML points at v1). Use MODE=full DATASET_VERSION=${DATASET_VERSION}." >&2
  exit 2
fi
if [[ "${EVAL_ONLY_RESUME}" == "1" && "${FORCE_REMERGE}" == "1" ]]; then
  echo "ERROR: EVAL_ONLY_RESUME=1 cannot be combined with FORCE_REMERGE=1 (prime-rl is skipped in eval-only resume)." >&2
  exit 2
fi

# Exact pinned versions (matching Phase B, Phase C v1/v2, & external audit requirements)
PRIME_RL_REPO="${PRIME_RL_REPO:-https://github.com/PrimeIntellect-ai/prime-rl.git}"
PRIME_RL_COMMIT="${PRIME_RL_COMMIT:-ae84c92}"
COSMREG_REPO="${COSMREG_REPO:-https://github.com/snktd/cosmreg-gym.git}"
REPO_BRANCH="${REPO_BRANCH:-stage3-phase34}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"

# Pinned dataset SHA-256 hashes (v1 vs v2 vs v3)
V1_TRAIN_SHA256="3de08cd080e7329f97847b0a0572ef45112d126dc775a472580938e960374f66"
V1_VAL_SHA256="a844127ca0767322f34d970edc815bcafc982b2409764f42e6993de86f7aa0bd"
V2_TRAIN_SHA256="96f483aa24c9c02011e036d0db792be43adea4f8918310594b778e8384088b6b"
V2_VAL_SHA256="cd4f2de34f7776fcefbba7a981accd4a405cdf5590504d66fa91327b5e6191f9"
V3_TRAIN_SHA256="d27f8bf11dd3275170024f6735892c85e648a44c7f8d185b19b3f8b2604ac6ac"
V3_VAL_SHA256="c0029e05febb59e527bc3853290e11d3c41a077d179f57a44df28a086895c3fe"

# Isolated directories on fast local container disk (/root); persistent outputs go under /workspace
REPO_DIR="${REPO_DIR:-/root/cosmreg-gym}"
PRIME_RL_DIR="${PRIME_RL_DIR:-/root/prime-rl}"
VLLM_VENV="${VLLM_VENV:-/root/vllm-env}"
HF_HOME="${HF_HOME_OVERRIDE:-/root/hf_cache}"
RUN_ROOT="${RUN_ROOT:-/workspace/runs/stage3}"
MERGED_ROOT="${MERGED_ROOT:-/workspace/merged}"
RESULTS_ROOT="${RESULTS_ROOT:-/workspace/results/stage3}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_LOG="${VLLM_LOG:-/tmp/vllm_phase_c_${DATASET_VERSION}.log}"
CONCURRENCY="${CONCURRENCY:-12}"
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
TRAINER_LOSS_TOL="${TRAINER_LOSS_TOL:-0.01}"
LOSS_TOL="${LOSS_TOL:-0.005}"
EXPECTED_CHAT_TEMPLATE_SHA256="${EXPECTED_CHAT_TEMPLATE_SHA256:-a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715}"

# Eval-only resume defaults (skips prime-rl/mamba-ssm build + training + re-merging; finishes vLLM evals only)
if [[ "${EVAL_ONLY_RESUME}" == "1" ]]; then
  MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-3600}"  # 1.0h hard watchdog (~$3 max; ~25-30m typical)
  MIN_ROOT_FREE_GB="${MIN_ROOT_FREE_GB:-25}"          # No prime-rl venv or base HF weights needed
  MIN_WORKSPACE_FREE_GB="${MIN_WORKSPACE_FREE_GB:-5}" # Merged BF16 dirs already exist on /workspace
fi

# Version-scoped dataset paths, expected hashes, watchdog, and eval defaults
if [[ "${DATASET_VERSION}" == "v2" || "${DATASET_VERSION}" == "v3" ]]; then
  DATASET_REL_DIR="data_rl/stage3/sft_qwen35_reasoning_${DATASET_VERSION}"
  if [[ "${DATASET_VERSION}" == "v3" ]]; then
    EXPECTED_TRAIN_SHA256="${V3_TRAIN_SHA256}"
    EXPECTED_VAL_SHA256="${V3_VAL_SHA256}"
  else
    EXPECTED_TRAIN_SHA256="${V2_TRAIN_SHA256}"
    EXPECTED_VAL_SHA256="${V2_VAL_SHA256}"
  fi
  UV_CACHE_DIR="/root/.cache/uv_${DATASET_VERSION}"
  MIN_WORKSPACE_FREE_GB="${MIN_WORKSPACE_FREE_GB:-60}"
  MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-14400}"  # 4.0h hard watchdog (spend cap $15)
  if [[ -z "${RUN_TRAIN30_EVAL}" ]]; then
    RUN_TRAIN30_EVAL="1"
  fi
else
  DATASET_REL_DIR="data_rl/stage3/sft_qwen35_reasoning"
  EXPECTED_TRAIN_SHA256="${V1_TRAIN_SHA256}"
  EXPECTED_VAL_SHA256="${V1_VAL_SHA256}"
  UV_CACHE_DIR="/root/.cache/uv"
  if [[ "${MODE}" == "smoke" ]]; then
    MIN_WORKSPACE_FREE_GB="${MIN_WORKSPACE_FREE_GB:-30}"
    MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-2700}"   # 45 minutes hard watchdog for smoke
  else
    MIN_WORKSPACE_FREE_GB="${MIN_WORKSPACE_FREE_GB:-60}"
    MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-36000}"  # 10 hours legacy v1 full watchdog
  fi
  if [[ -z "${RUN_TRAIN30_EVAL}" ]]; then
    RUN_TRAIN30_EVAL="0"
  fi
fi

DATASET_DIR="${REPO_DIR}/${DATASET_REL_DIR}"
VAL_JSONL_PATH="${DATASET_DIR}/validation.jsonl"
MIN_CUDA_MAJOR="${MIN_CUDA_MAJOR:-13}"
MIN_DRIVER_MAJOR="${MIN_DRIVER_MAJOR:-580}"
MIN_ROOT_FREE_GB="${MIN_ROOT_FREE_GB:-50}"

export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export UV_CACHE_DIR
export UV_LINK_MODE="copy"
export HF_HOME

# Safe recursive delete guard: in v2/v3 mode NEVER rm -rf any path without that exact version tag in its basename.
safe_rm_rf() {
  local target="${1:-}"
  local base=""
  if [[ -z "${target}" || "${target}" == "/" || "${target}" == "/workspace" || "${target}" == "/root" ]]; then
    echo "ERROR: Refusing unsafe rm -rf on target='${target}'!" >&2
    exit 1
  fi
  base="$(basename -- "${target}")"
  if [[ "${DATASET_VERSION}" != "v1" && ( "${target}" != *"${DATASET_VERSION}"* || "${base}" != *"${DATASET_VERSION}"* ) ]]; then
    echo "ERROR: ${DATASET_VERSION} safety guard refused rm -rf on path without '${DATASET_VERSION}' in basename: '${target}'!" >&2
    exit 1
  fi
  rm -rf -- "${target}"
}

merged_dir_for_step() {
  local step="$1"
  if [[ "${DATASET_VERSION}" != "v1" ]]; then
    echo "${MERGED_ROOT}/sft_${DATASET_VERSION}_step${step}_bf16"
  elif [[ "${MODE}" == "smoke" ]]; then
    echo "${MERGED_ROOT}/sft_smoke_step${step}_bf16"
  else
    echo "${MERGED_ROOT}/sft_step${step}_bf16"
  fi
}

val_out_dir_for_step() {
  local step="$1"
  if [[ "${DATASET_VERSION}" != "v1" ]]; then
    echo "${RESULTS_ROOT}/sft_${DATASET_VERSION}_step${step}_val_avg4"
  elif [[ "${MODE}" == "smoke" ]]; then
    echo "${RESULTS_ROOT}/sft_smoke_step${step}_val5x4"
  else
    echo "${RESULTS_ROOT}/sft_step${step}_val_avg4"
  fi
}

train30_out_dir_for_step() {
  local step="$1"
  if [[ "${DATASET_VERSION}" != "v1" ]]; then
    echo "${RESULTS_ROOT}/sft_${DATASET_VERSION}_step${step}_train30_fresh_k4"
  else
    echo "${RESULTS_ROOT}/sft_step${step}_train30_fresh_k4"
  fi
}

ckpt_label_for_step() {
  local step="$1"
  if [[ "${DATASET_VERSION}" != "v1" ]]; then
    echo "sft_${DATASET_VERSION}_step${step}"
  elif [[ "${MODE}" == "smoke" ]]; then
    echo "sft_smoke_step${step}"
  else
    echo "sft_step${step}"
  fi
}

# Plan exact TOML, run name, merge steps, and eval steps UP FRONT (checked during preflight)
RUN_STAMP="$(date -u +%Y%m%d_%H%M%S)"
SFT_EXTRA_ARGS=()
IS_RESUMING_VERSIONED=0
if [[ "${DATASET_VERSION}" == "v2" && ( "${RESUME_V2}" == "1" || "${EVAL_ONLY_RESUME}" == "1" || -n "${RESUME_RUN_DIR:-}" ) ]]; then
  IS_RESUMING_VERSIONED=1
elif [[ "${DATASET_VERSION}" == "v3" && ( "${RESUME_V3}" == "1" || "${EVAL_ONLY_RESUME}" == "1" || -n "${RESUME_RUN_DIR:-}" ) ]]; then
  IS_RESUMING_VERSIONED=1
fi

if [[ "${DATASET_VERSION}" != "v1" ]]; then
  SFT_TOML="${REPO_DIR}/configs/stage3/sft_warmstart_qwen3_5_9b_runpod_lora_${DATASET_VERSION}.toml"
  RUN_NAME="${RUN_NAME_OVERRIDE:-cosmreg-v024-sft-qwen35-9b-lora-${DATASET_VERSION}}"
  STEPS_TO_MERGE=(80 160)
  if [[ -n "${EVAL_STEPS}" ]]; then
    read -r -a STEPS_TO_EVAL <<< "${EVAL_STEPS//,/ }"
  else
    # Gate both merges (step_80 and step_160), evaluate step_160 ONLY (eval step_80 later only if step_160 regresses)
    STEPS_TO_EVAL=(160)
  fi
  EVAL_COUNT=120
  EVAL_ROLLOUTS=4
elif [[ "${MODE}" == "smoke" ]]; then
  SFT_TOML="${REPO_DIR}/configs/stage3/sft_warmstart_qwen3_5_9b_runpod_lora_smoke2.toml"
  RUN_NAME="${RUN_NAME_OVERRIDE:-cosmreg-v024-sft-qwen35-9b-lora-smoke2-${RUN_STAMP}}"
  STEPS_TO_MERGE=(1)
  STEPS_TO_EVAL=(1)
  EVAL_COUNT=5
  EVAL_ROLLOUTS=4
else
  SFT_TOML="${REPO_DIR}/configs/stage3/sft_warmstart_qwen3_5_9b_runpod_lora.toml"
  RUN_NAME="${RUN_NAME_OVERRIDE:-cosmreg-v024-sft-qwen35-9b-lora}"
  STEPS_TO_MERGE=(80 160)
  if [[ -n "${EVAL_STEPS}" ]]; then
    read -r -a STEPS_TO_EVAL <<< "${EVAL_STEPS//,/ }"
  else
    STEPS_TO_EVAL=(80 160)
  fi
  EVAL_COUNT=120
  EVAL_ROLLOUTS=4
fi

RUN_DIR="${RESUME_RUN_DIR:-${RUN_ROOT}/${RUN_NAME}}"
SFT_LOG="${RUN_ROOT}/${RUN_NAME}_sft.log"

VLLM_PID=""
VRAM_MON_PID=""
WATCHDOG_PID=""
VRAM_LOG="/tmp/phase_c_vram_peak_${DATASET_VERSION}.log"
CLEANUP_RAN=0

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
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM server (pid=${VLLM_PID})..."
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID}..."
    if command -v runpodctl >/dev/null 2>&1; then
      runpodctl stop pod "${RUNPOD_POD_ID}" || true
      echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (GPU compute billing paused), NOT terminated."
      echo "           After retrieving your logs/results, click TERMINATE in the RunPod console to release storage."
    else
      echo "WARNING: runpodctl not found; please STOP/TERMINATE pod ${RUNPOD_POD_ID} manually!" >&2
    fi
  else
    echo "NOTE: AUTO_STOP_POD=${AUTO_STOP_POD} (RUNPOD_POD_ID='${RUNPOD_POD_ID:-unset}'). Remember to stop/terminate the pod manually."
  fi
  exit "${exit_code}"
}
trap 'echo "Received termination signal; triggering cleanup..." >&2; exit 124' TERM INT
trap cleanup EXIT

# Launch max-runtime watchdog immediately so even a hung foreground trainer/eval cannot burn idle GPU hours.
# Bash defers TERM traps until foreground commands exit, so the watchdog directly kills descendants +
# the process group and calls runpodctl stop pod itself.
if [[ "${MAX_RUNTIME_SECONDS}" -gt 0 ]]; then
  MAIN_PID="$$"
  MAIN_PGID="$(ps -o pgid= -p "${MAIN_PID}" 2>/dev/null | tr -d ' ' || true)"
  (
    sleep "${MAX_RUNTIME_SECONDS}" &
    SLEEP_PID=$!
    trap 'kill -TERM "${SLEEP_PID}" 2>/dev/null || true; exit 0' TERM INT
    wait "${SLEEP_PID}" || exit 0

    trap '' TERM INT HUP
    WD_PID="${BASHPID}"
    echo "ERROR: Max-runtime watchdog (${MAX_RUNTIME_SECONDS}s) exceeded! Killing process group and stopping pod..." >&2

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
    sleep 5
    _kill_descendants KILL "${MAIN_PID}"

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
fi

echo "=== CosmReg-Gym Stage 3 Phase C Runner (mode=${MODE}, dataset_version=${DATASET_VERSION}, eval_only_resume=${EVAL_ONLY_RESUME}) ==="
echo "cosmreg-gym branch=${REPO_BRANCH} | prime-rl commit=${PRIME_RL_COMMIT} | vLLM==${VLLM_VERSION}"
echo "HF_HOME=${HF_HOME} | RUN_DIR=${RUN_DIR} | MERGED_ROOT=${MERGED_ROOT} | RESULTS_ROOT=${RESULTS_ROOT}"
echo "STEPS_TO_MERGE=(${STEPS_TO_MERGE[*]}) | STEPS_TO_EVAL=(${STEPS_TO_EVAL[*]}) | RUN_TRAIN30_EVAL=${RUN_TRAIN30_EVAL}"
echo "MAX_RUNTIME_SECONDS=${MAX_RUNTIME_SECONDS}s | AUTO_STOP_POD=${AUTO_STOP_POD} | RESUME_V2=${RESUME_V2} | RESUME_V3=${RESUME_V3} | EVAL_ONLY_RESUME=${EVAL_ONLY_RESUME}"

# ---------------------------------------------------------------------------
# [0/7] Preflight checks BEFORE any install, clone, or model download
# ---------------------------------------------------------------------------
echo "[0/7] Running preflight checks (driver/CUDA 13.0, build tools, disk, path/resume guards)..."
PREFLIGHT_FAIL=0

# 0a. nvidia-smi driver version vs. torch 2.14.0+cu130
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: nvidia-smi not found on PATH." >&2
  PREFLIGHT_FAIL=1
else
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)"
  DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 || true)"
  CUDA_HEADER_VER="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
  echo "  GPU: ${GPU_NAME:-unknown} | Driver: ${DRIVER_VER:-unknown} | nvidia-smi CUDA Version: ${CUDA_HEADER_VER:-unknown}"
  DRIVER_MAJOR="${DRIVER_VER%%.*}"
  CUDA_MAJOR="${CUDA_HEADER_VER%%.*}"
  if [[ -z "${DRIVER_MAJOR}" || ! "${DRIVER_MAJOR}" =~ ^[0-9]+$ || "${DRIVER_MAJOR}" -lt "${MIN_DRIVER_MAJOR}" ]]; then
    echo "PREFLIGHT FAIL: NVIDIA driver '${DRIVER_VER:-missing}' is below ${MIN_DRIVER_MAJOR}.x required for torch 2.14.0+cu130." >&2
    PREFLIGHT_FAIL=1
  fi
  if [[ -z "${CUDA_MAJOR}" || ! "${CUDA_MAJOR}" =~ ^[0-9]+$ || "${CUDA_MAJOR}" -lt "${MIN_CUDA_MAJOR}" ]]; then
    echo "PREFLIGHT FAIL: nvidia-smi CUDA Version '${CUDA_HEADER_VER:-missing}' is below ${MIN_CUDA_MAJOR}.0 required for torch 2.14.0+cu130." >&2
    PREFLIGHT_FAIL=1
  fi
fi

# 0b. nvcc + gcc + g++ (mamba-ssm builds from source in uv sync --extra train; not needed in EVAL_ONLY_RESUME=1)
if [[ "${EVAL_ONLY_RESUME}" == "1" ]]; then
  echo "  nvcc/gcc: skipped (EVAL_ONLY_RESUME=1; no prime-rl / mamba-ssm source build)"
else
  if [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  fi
  if ! command -v nvcc >/dev/null 2>&1; then
    echo "PREFLIGHT FAIL: nvcc not found (required to build mamba-ssm from source). Use a CUDA toolkit image (e.g. CUDA 13.2 devel/PyTorch)." >&2
    PREFLIGHT_FAIL=1
  else
    NVCC_VER="$(nvcc --version | tail -n 1 || true)"
    echo "  nvcc: $(command -v nvcc) (${NVCC_VER})"
  fi

  if ! command -v gcc >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
    echo "PREFLIGHT FAIL: gcc/g++ not found (required to build mamba-ssm from source)." >&2
    PREFLIGHT_FAIL=1
  else
    echo "  gcc:  $(gcc --version | head -n 1)"
  fi
fi

# 0c. Free disk space on /root and /workspace
if [[ ! -d "/workspace" ]]; then
  echo "PREFLIGHT FAIL: /workspace directory does not exist (mount your RunPod volume/object store at /workspace)." >&2
  PREFLIGHT_FAIL=1
else
  ROOT_FREE_GB="$(df -BG --output=avail /root | tail -n 1 | tr -dc '0-9')"
  WS_FREE_GB="$(df -BG --output=avail /workspace | tail -n 1 | tr -dc '0-9')"
  echo "  Disk free: /root=${ROOT_FREE_GB:-0} GiB (min ${MIN_ROOT_FREE_GB} GiB) | /workspace=${WS_FREE_GB:-0} GiB (min ${MIN_WORKSPACE_FREE_GB} GiB)"
  if [[ -z "${ROOT_FREE_GB}" || "${ROOT_FREE_GB}" -lt "${MIN_ROOT_FREE_GB}" ]]; then
    echo "PREFLIGHT FAIL: /root has ${ROOT_FREE_GB:-0} GiB free (< ${MIN_ROOT_FREE_GB} GiB required for HF cache + isolated venvs; set RunPod Container Disk >= 80 GB)." >&2
    PREFLIGHT_FAIL=1
  fi
  if [[ -z "${WS_FREE_GB}" || "${WS_FREE_GB}" -lt "${MIN_WORKSPACE_FREE_GB}" ]]; then
    echo "PREFLIGHT FAIL: /workspace has ${WS_FREE_GB:-0} GiB free (< ${MIN_WORKSPACE_FREE_GB} GiB required for checkpoints + both v2 merges while keeping v1 untouched)." >&2
    PREFLIGHT_FAIL=1
  fi
fi

# 0d. Strict v2/v3 path isolation & existing-directory abort guard (runs BEFORE any install!)
if [[ "${DATASET_VERSION}" != "v1" ]]; then
  PLANNED_VERSIONED_DIRS=("${RUN_DIR}")
  for _s in "${STEPS_TO_MERGE[@]}"; do
    PLANNED_VERSIONED_DIRS+=("$(merged_dir_for_step "${_s}")")
  done
  for _s in "${STEPS_TO_EVAL[@]}"; do
    PLANNED_VERSIONED_DIRS+=("$(val_out_dir_for_step "${_s}")")
    if [[ "${RUN_TRAIN30_EVAL}" == "1" ]]; then
      PLANNED_VERSIONED_DIRS+=("$(train30_out_dir_for_step "${_s}")")
    fi
  done

  for _p in "${SFT_TOML}" "${DATASET_DIR}" "${VAL_JSONL_PATH}" "${SFT_LOG}" "${PLANNED_VERSIONED_DIRS[@]}"; do
    if [[ "${_p}" != *"${DATASET_VERSION}"* ]]; then
      echo "PREFLIGHT FAIL: ${DATASET_VERSION} mode requires every config/dataset/output path to contain '${DATASET_VERSION}', got '${_p}'!" >&2
      PREFLIGHT_FAIL=1
    fi
  done

  if [[ "${IS_RESUMING_VERSIONED}" == "0" ]]; then
    for _d in "${PLANNED_VERSIONED_DIRS[@]}"; do
      if [[ -e "${_d}" ]]; then
        echo "PREFLIGHT FAIL: ${DATASET_VERSION} output dir already exists: '${_d}'. Aborting to protect existing artifacts (set RESUME_${DATASET_VERSION^^}=1 or RESUME_RUN_DIR=<${DATASET_VERSION}_run_dir> to resume)." >&2
        PREFLIGHT_FAIL=1
      fi
    done
  else
    echo "  ${DATASET_VERSION} resume mode active (RESUME_V2=${RESUME_V2}, RESUME_V3=${RESUME_V3}, EVAL_ONLY_RESUME=${EVAL_ONLY_RESUME}, RESUME_RUN_DIR='${RESUME_RUN_DIR:-}')."
    if [[ "${EVAL_ONLY_RESUME}" == "1" ]]; then
      if [[ ! -d "${RUN_DIR}" ]]; then
        echo "PREFLIGHT FAIL: EVAL_ONLY_RESUME=1 requires existing RUN_DIR='${RUN_DIR}' (is your RunPod Network Volume / Object Store mounted at /workspace?)." >&2
        PREFLIGHT_FAIL=1
      fi
    elif [[ -n "${RESUME_RUN_DIR:-}" && ! -d "${RUN_DIR}" ]]; then
      echo "PREFLIGHT FAIL: RESUME_RUN_DIR='${RUN_DIR}' does not exist!" >&2
      PREFLIGHT_FAIL=1
    elif [[ -z "${RESUME_RUN_DIR:-}" && -d "${RUN_DIR}" ]]; then
      if compgen -G "${RUN_DIR}/checkpoints/step_*" >/dev/null 2>&1; then
        echo "  Existing ${DATASET_VERSION} run with checkpoints found at ${RUN_DIR}; will pass --resume to sft."
        SFT_EXTRA_ARGS+=(--resume)
      else
        echo "PREFLIGHT FAIL: ${DATASET_VERSION} resume enabled but ${RUN_DIR} has no checkpoints/step_* to resume from!" >&2
        PREFLIGHT_FAIL=1
      fi
    fi
  fi
fi

# 0e. Eval-only resume preflight: assert pre-merged BF16 dirs + parity reports exist BEFORE any install!
if [[ "${EVAL_ONLY_RESUME}" == "1" ]]; then
  for _s in "${STEPS_TO_MERGE[@]}"; do
    _md="$(merged_dir_for_step "${_s}")"
    if [[ ! -f "${_md}/model.safetensors.index.json" || ! -f "${_md}/merge_parity_report.json" ]]; then
      echo "PREFLIGHT FAIL: EVAL_ONLY_RESUME=1 requires pre-merged checkpoint + merge_parity_report.json at '${_md}'!" >&2
      PREFLIGHT_FAIL=1
    else
      echo "  Found pre-merged checkpoint + parity report: ${_md}"
    fi
  done
  for _s in "${STEPS_TO_EVAL[@]}"; do
    _od="$(val_out_dir_for_step "${_s}")"
    _ckpt_file="$(ls -1 "${_od}"/*.checkpoint.jsonl 2>/dev/null | head -n 1 || true)"
    _ckpt_lines=0
    if [[ -n "${_ckpt_file}" && -f "${_ckpt_file}" ]]; then
      _ckpt_lines="$(wc -l < "${_ckpt_file}" | tr -dc '0-9')"
    fi
    echo "  Existing val checkpoint for step_${_s}: ${_ckpt_lines} lines (${_ckpt_file:-none yet})"
    if [[ "${REQUIRE_RESUME_VAL_LINES}" -gt 0 && "${_ckpt_lines}" -lt "${REQUIRE_RESUME_VAL_LINES}" ]]; then
      echo "PREFLIGHT FAIL: REQUIRE_RESUME_VAL_LINES=${REQUIRE_RESUME_VAL_LINES} set, but step_${_s} val checkpoint has only ${_ckpt_lines} lines in '${_od}'! Check that /workspace is mounted." >&2
      PREFLIGHT_FAIL=1
    fi
  done
fi

if [[ "${PREFLIGHT_FAIL}" != "0" ]]; then
  echo "ERROR: Preflight failed before installing any packages. Aborting cleanly." >&2
  exit 1
fi
echo "Preflight PASSED."

mkdir -p "${HF_HOME}" "${RUN_ROOT}" "${MERGED_ROOT}" "${RESULTS_ROOT}"

# ---------------------------------------------------------------------------
# [1/7] Ensure uv & CosmReg-Gym isolated environment (/root/cosmreg-gym)
# ---------------------------------------------------------------------------
echo "[1/7] Setting up uv & CosmReg-Gym (${REPO_DIR} @ ${REPO_BRANCH})..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [[ ! -d "${REPO_DIR}/.git" ]]; then
  git clone --branch "${REPO_BRANCH}" "${COSMREG_REPO}" "${REPO_DIR}"
else
  git -C "${REPO_DIR}" fetch origin "${REPO_BRANCH}"
  git -C "${REPO_DIR}" checkout "${REPO_BRANCH}"
  git -C "${REPO_DIR}" reset --hard "origin/${REPO_BRANCH}"
fi

(
  cd "${REPO_DIR}"
  uv sync
)
safe_rm_rf "${UV_CACHE_DIR}"

# ---------------------------------------------------------------------------
# [2/7] Regenerate Qwen3.5 SFT + held-out val50 dataset with SHA-256 gate
# ---------------------------------------------------------------------------
echo "[2/7] Exporting & SHA-256 verifying Qwen3.5 SFT dataset (${DATASET_VERSION} -> ${DATASET_DIR})..."
(
  cd "${REPO_DIR}"
  uv run python scripts/export_stage3_sft_qwen35.py \
    --dataset-version "${DATASET_VERSION}" \
    --out-dir "${DATASET_REL_DIR}" \
    --verify-expected-sha256
)

# ---------------------------------------------------------------------------
# [3/7] Install prime-rl pinned to exact commit ae84c92 in isolated venv
# ---------------------------------------------------------------------------
if [[ "${EVAL_ONLY_RESUME}" == "1" ]]; then
  echo "[3/7] EVAL_ONLY_RESUME=1: skipping prime-rl clone and mamba-ssm source build (merges already verified on /workspace)."
else
  echo "[3/7] Setting up isolated prime-rl (${PRIME_RL_DIR} @ ${PRIME_RL_COMMIT})..."
  if [[ ! -d "${PRIME_RL_DIR}/.git" ]]; then
    git clone "${PRIME_RL_REPO}" "${PRIME_RL_DIR}"
  fi
  git -C "${PRIME_RL_DIR}" fetch --all --tags
  git -C "${PRIME_RL_DIR}" checkout "${PRIME_RL_COMMIT}"

  ACTUAL_PRIME_HEAD="$(git -C "${PRIME_RL_DIR}" rev-parse HEAD)"
  if [[ "${ACTUAL_PRIME_HEAD}" != "${PRIME_RL_COMMIT}"* ]]; then
    echo "ERROR: prime-rl HEAD '${ACTUAL_PRIME_HEAD}' does not match pinned commit '${PRIME_RL_COMMIT}'!" >&2
    exit 1
  fi
  echo "Verified prime-rl HEAD=${ACTUAL_PRIME_HEAD}"

  # Rewrite SSH submodule URLs to HTTPS so fresh pods without GitHub SSH keys initialize cleanly
  (
    cd "${PRIME_RL_DIR}"
    GIT_CONFIG_COUNT=1 \
    GIT_CONFIG_KEY_0="url.https://github.com/.insteadOf" \
    GIT_CONFIG_VALUE_0="git@github.com:" \
    git submodule update --init -- deps/verifiers deps/renderers deps/prime-envs deps/pydantic-config
    uv sync --extra train --extra flash-attn-3 --extra flash-attn
  )
  safe_rm_rf "${UV_CACHE_DIR}"

  # Sanity-verify isolated prime-rl venv imports (torch, transformers, safetensors, datasets, renderers)
  "${PRIME_RL_DIR}/.venv/bin/python" -c "import torch, transformers, safetensors, datasets, renderers, prime_rl; print('prime-rl venv OK:', torch.__version__, transformers.__version__)"
fi

# ---------------------------------------------------------------------------
# [4/7] Prepare isolated vLLM==0.35.0 venv (/root/vllm-env)
# ---------------------------------------------------------------------------
echo "[4/7] Ensuring isolated vLLM==${VLLM_VERSION} venv (${VLLM_VENV})..."
if [[ ! -x "${VLLM_VENV}/bin/vllm" ]]; then
  uv venv --python 3.12 "${VLLM_VENV}"
  uv pip install --python "${VLLM_VENV}/bin/python" "vllm==${VLLM_VERSION}"
else
  INSTALLED_VLLM="$("${VLLM_VENV}/bin/python" -c 'import vllm; print(vllm.__version__)')"
  if [[ "${INSTALLED_VLLM}" != "${VLLM_VERSION}" ]]; then
    uv pip install --python "${VLLM_VENV}/bin/python" --force-reinstall "vllm==${VLLM_VERSION}"
  fi
fi
safe_rm_rf "${UV_CACHE_DIR}"

# Legacy v1 full-run resume behavior (preserved untouched for DATASET_VERSION=v1)
if [[ "${DATASET_VERSION}" == "v1" && "${MODE}" == "full" && "${EVAL_ONLY_RESUME}" != "1" && -z "${RESUME_RUN_DIR:-}" ]]; then
  if [[ -d "${RUN_ROOT}/${RUN_NAME}" ]]; then
    if compgen -G "${RUN_ROOT}/${RUN_NAME}/checkpoints/step_*" >/dev/null 2>&1; then
      echo "Existing full run with checkpoints found at ${RUN_ROOT}/${RUN_NAME}; resuming..."
      SFT_EXTRA_ARGS+=(--resume)
    else
      echo "Existing failed/empty run dir found at ${RUN_ROOT}/${RUN_NAME} (no checkpoints); using fresh timestamped run name."
      RUN_NAME="${RUN_NAME}-${RUN_STAMP}"
      RUN_DIR="${RUN_ROOT}/${RUN_NAME}"
      SFT_LOG="${RUN_ROOT}/${RUN_NAME}_sft.log"
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Pre-Training Space Audit + Resolved TOML / SHA-256 / v1-Leakage Gate
# ---------------------------------------------------------------------------
echo "=== Pre-Training Workspace Disk & Directory Audit ==="
echo "Free disk on /root before model download: $(df -h /root | tail -n 1)"
df -h /workspace
WS_FREE_GB_PRE="$(df -BG --output=avail /workspace | tail -n 1 | tr -dc '0-9')"
if [[ -z "${WS_FREE_GB_PRE}" || "${WS_FREE_GB_PRE}" -lt "${MIN_WORKSPACE_FREE_GB}" ]]; then
  echo "ERROR: /workspace free space (${WS_FREE_GB_PRE:-0} GiB) < ${MIN_WORKSPACE_FREE_GB} GiB required for both merges while keeping v1 untouched!" >&2
  exit 1
fi
ls -la "${RUN_ROOT}" "${MERGED_ROOT}" "${RESULTS_ROOT}" 2>/dev/null || true

PLANNED_MERGE_CSV=""
for _s in "${STEPS_TO_MERGE[@]}"; do
  PLANNED_MERGE_CSV+="$(merged_dir_for_step "${_s}"),"
done
PLANNED_EVAL_CSV=""
for _s in "${STEPS_TO_EVAL[@]}"; do
  PLANNED_EVAL_CSV+="$(val_out_dir_for_step "${_s}"),"
  if [[ "${RUN_TRAIN30_EVAL}" == "1" ]]; then
    PLANNED_EVAL_CSV+="$(train30_out_dir_for_step "${_s}"),"
  fi
done

if [[ "${EVAL_ONLY_RESUME}" == "1" ]]; then
  echo "=== Eval-Only Resume Verification (Dataset SHA-256, Zero Prior-Version Leakage & Pre-Merged Parity) ==="
  "${REPO_DIR}/.venv/bin/python" -c "
import hashlib, json, sys
from pathlib import Path

dataset_version = '${DATASET_VERSION}'
run_name = '${RUN_NAME}'
run_dir = '${RUN_DIR}'
dataset_dir = Path('${DATASET_DIR}')
val_jsonl = Path('${VAL_JSONL_PATH}')
expected_train_sha = '${EXPECTED_TRAIN_SHA256}'
expected_val_sha = '${EXPECTED_VAL_SHA256}'
merged_dirs = [p for p in '${PLANNED_MERGE_CSV}'.split(',') if p]
result_dirs = [p for p in '${PLANNED_EVAL_CSV}'.split(',') if p]

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

actual_train_sha = sha256_file(dataset_dir / 'train.jsonl')
actual_val_sha = sha256_file(val_jsonl)
errors = []
if actual_train_sha != expected_train_sha:
    errors.append(f'train.jsonl sha256={actual_train_sha} != expected={expected_train_sha}')
if actual_val_sha != expected_val_sha:
    errors.append(f'validation.jsonl sha256={actual_val_sha} != expected={expected_val_sha}')
if dataset_version != 'v1':
    for label, path_str in [
        ('run_name', run_name),
        ('run_dir', run_dir),
        ('dataset_dir', str(dataset_dir)),
    ] + [(f'merged_dir[{i}]', p) for i, p in enumerate(merged_dirs)] + [(f'result_dir[{i}]', p) for i, p in enumerate(result_dirs)]:
        if dataset_version not in path_str:
            errors.append(f'{label}={path_str!r} does not contain {dataset_version!r}')
for md in merged_dirs:
    rpt_path = Path(md) / 'merge_parity_report.json'
    if not rpt_path.is_file():
        errors.append(f'Missing merge_parity_report.json at {rpt_path}')
        continue
    rpt = json.loads(rpt_path.read_text(encoding='utf-8'))
    if (rpt.get('parity_gate') or {}).get('passed') is not True:
        errors.append(f'merge_parity_report.json parity_gate.passed is not True at {rpt_path}')
if errors:
    for err in errors:
        print(f'ERROR: Eval-only resume gate failed: {err}', file=sys.stderr)
    raise SystemExit(1)
print(f'OK: Eval-only resume dataset SHA-256, path isolation, and pre-merged parity gate PASSED ({dataset_version}).')
"
else
  echo "=== Pre-Training Resolved Config, Dataset SHA-256 & v1-Leakage Verification ==="
  "${PRIME_RL_DIR}/.venv/bin/python" -c "
import hashlib, json, sys
from pathlib import Path
from pydantic_config import cli
from prime_rl.configs.entrypoints.sft import SFTConfig

dataset_version = '${DATASET_VERSION}'
sft_toml = Path('${SFT_TOML}')
run_name = '${RUN_NAME}'
run_dir = '${RUN_DIR}'
sft_log = '${SFT_LOG}'
dataset_dir = Path('${DATASET_DIR}')
val_jsonl = Path('${VAL_JSONL_PATH}')
expected_train_sha = '${EXPECTED_TRAIN_SHA256}'
expected_val_sha = '${EXPECTED_VAL_SHA256}'
v1_train_sha = '${V1_TRAIN_SHA256}'
v1_val_sha = '${V1_VAL_SHA256}'
merged_dirs = [p for p in '${PLANNED_MERGE_CSV}'.split(',') if p]
result_dirs = [p for p in '${PLANNED_EVAL_CSV}'.split(',') if p]

if not sft_toml.is_file():
    raise SystemExit(f'ERROR: SFT TOML not found: {sft_toml}')

sys.argv = ['sft', '@', str(sft_toml), '--run.name', run_name]
cfg = cli(SFTConfig)

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

train_jsonl = dataset_dir / 'train.jsonl'
actual_train_sha = sha256_file(train_jsonl)
actual_val_sha = sha256_file(val_jsonl)

resolved_summary = {
    'dataset_version': dataset_version,
    'toml_path': str(sft_toml),
    'mode': cfg.mode,
    'max_steps': cfg.max_steps,
    'output_dir': str(cfg.output_dir),
    'run_name': cfg.run.name,
    'run_dir_resolved': str(Path(cfg.output_dir) / cfg.run.dir),
    'run_dir_script': run_dir,
    'sft_log': sft_log,
    'model_name': cfg.model.name,
    'model_compile': cfg.model.compile,
    'lora': {
        'rank': cfg.model.lora.rank,
        'alpha': cfg.model.lora.alpha,
        'target_modules': list(cfg.model.lora.target_modules),
    },
    'optim_lr': cfg.optim.lr,
    'data_sources': [{'name': s.name, 'dataset': s.dataset, 'split': s.split} for s in cfg.data.source],
    'val_data_sources': [{'name': s.name, 'dataset': s.dataset, 'split': s.split} for s in cfg.val.data.source],
    'merge_val_jsonl': str(val_jsonl),
    'train_jsonl_sha256': actual_train_sha,
    'val_jsonl_sha256': actual_val_sha,
    'merged_dirs': merged_dirs,
    'result_dirs': result_dirs,
}
print('--- Resolved SFTConfig & Output Paths ---')
print(json.dumps(resolved_summary, indent=2))
print('--- Full TOML Content ---')
print(sft_toml.read_text(encoding='utf-8').strip())
print('--- End TOML Content ---')

errors = []
if actual_train_sha != expected_train_sha:
    errors.append(f'train.jsonl sha256={actual_train_sha} != expected={expected_train_sha}')
if actual_val_sha != expected_val_sha:
    errors.append(f'validation.jsonl sha256={actual_val_sha} != expected={expected_val_sha}')
if cfg.model.compile is not None:
    errors.append(f'model.compile must be None (eager), got {cfg.model.compile!r}')

if dataset_version != 'v1':
    v2_train_sha = '${V2_TRAIN_SHA256}'
    v2_val_sha = '${V2_VAL_SHA256}'
    forbidden_prior_names = {
        'cosmreg-v024-sft-qwen35-9b-lora',
        'sft_step80_bf16',
        'sft_step160_bf16',
        'sft_step80_val_avg4',
        'sft_step160_val_avg4',
        'sft_step160_train30_fresh_k4',
        'sft_qwen35_reasoning',
    }
    if dataset_version == 'v3':
        forbidden_prior_names |= {
            'cosmreg-v024-sft-qwen35-9b-lora-v2',
            'sft_v2_step80_bf16',
            'sft_v2_step160_bf16',
            'sft_v2_step80_val_avg4',
            'sft_v2_step160_val_avg4',
            'sft_v2_step160_train30_fresh_k4',
            'sft_qwen35_reasoning_v2',
        }
        if actual_train_sha == v2_train_sha or actual_val_sha == v2_val_sha:
            errors.append('Dataset SHA-256 matches v2 hash while running v3!')
    if actual_train_sha == v1_train_sha or actual_val_sha == v1_val_sha:
        errors.append('Dataset SHA-256 matches v1 hash!')
    for label, path_str in [
        ('toml_path', str(sft_toml)),
        ('run_name', cfg.run.name),
        ('run_dir_resolved', str(Path(cfg.output_dir) / cfg.run.dir)),
        ('run_dir_script', run_dir),
        ('sft_log', sft_log),
        ('dataset_dir', str(dataset_dir)),
        ('merge_val_jsonl', str(val_jsonl)),
    ] + [(f'merged_dir[{i}]', p) for i, p in enumerate(merged_dirs)] + [(f'result_dir[{i}]', p) for i, p in enumerate(result_dirs)]:
        if dataset_version not in path_str:
            errors.append(f'{label}={path_str!r} does not contain {dataset_version!r}')
        if Path(path_str).name in forbidden_prior_names:
            errors.append(f'{label}={path_str!r} collides with protected prior-version path!')
    for src_group, srcs in [('data.source', cfg.data.source), ('val.data.source', cfg.val.data.source)]:
        for i, src in enumerate(srcs):
            if dataset_version not in str(src.dataset) or str(src.dataset).rstrip('/').endswith('/sft_qwen35_reasoning'):
                errors.append(f'{src_group}[{i}].dataset={src.dataset!r} points at prior version or lacks {dataset_version!r}!')
            if str(src.dataset) != str(dataset_dir):
                errors.append(f'{src_group}[{i}].dataset={src.dataset!r} != exported DATASET_DIR={str(dataset_dir)!r}!')

if errors:
    for err in errors:
        print(f'ERROR: Pre-training {dataset_version}/schema gate failed: {err}', file=sys.stderr)
    raise SystemExit(1)
print(f'OK: Pre-training SFTConfig schema, dataset SHA-256, and zero-prior-version-leakage gate PASSED ({dataset_version}).')
"
fi

# ---------------------------------------------------------------------------
# [5/7] Run LoRA SFT (smoke=2 steps | full=160 steps) + monitor peak VRAM
# ---------------------------------------------------------------------------
# Helper to find the newest attempt_N/trainer.log written during THIS run (or any attempt if RESUME_RUN_DIR is set)
latest_trainer_log() {
  local min_epoch="${1:-0}"
  "${REPO_DIR}/.venv/bin/python" -c "
import re
from pathlib import Path
logs_dir = Path('${RUN_DIR}') / 'logs'
if not logs_dir.is_dir():
    raise SystemExit(1)
cands = []
for p in logs_dir.glob('attempt_*/trainer.log'):
    st = p.stat()
    if ${min_epoch} > 0 and st.st_mtime + 2 < ${min_epoch}:
        continue
    m = re.search(r'attempt_(\d+)$', p.parent.name)
    cands.append((int(m.group(1)) if m else 0, st.st_mtime, str(p)))
if not cands:
    raise SystemExit(1)
cands.sort()
print(cands[-1][2])
"
}

if [[ -n "${RESUME_RUN_DIR:-}" || "${EVAL_ONLY_RESUME}" == "1" ]]; then
  echo "[5/7] Resume mode set (${RUN_DIR}, EVAL_ONLY_RESUME=${EVAL_ONLY_RESUME}); skipping SFT training..."
  if [[ ! -d "${RUN_DIR}" ]]; then
    echo "ERROR: RUN_DIR='${RUN_DIR}' does not exist!" >&2
    exit 1
  fi
  TRAINER_LOG_FILE="$(latest_trainer_log 0 2>/dev/null || true)"
else
  echo "[5/7] Launching prime-rl SFT (${SFT_TOML}, run.name=${RUN_NAME}) -> log: ${SFT_LOG}..."
  SFT_START_EPOCH="$(date +%s)"
  rm -f "${VRAM_LOG}"
  if command -v nvidia-smi >/dev/null 2>&1; then
    (
      while true; do
        nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits >> "${VRAM_LOG}" 2>/dev/null || true
        sleep 2
      done
    ) &
    VRAM_MON_PID=$!
  fi

  SFT_RC=0
  (
    cd "${PRIME_RL_DIR}"
    export VIRTUAL_ENV="${PRIME_RL_DIR}/.venv"
    export PATH="${PRIME_RL_DIR}/.venv/bin:${PATH}"
    RESOLVED_TORCHRUN="$(command -v torchrun)"
    echo "Verified torchrun binary: ${RESOLVED_TORCHRUN}"
    if [[ "${RESOLVED_TORCHRUN}" != "${PRIME_RL_DIR}/.venv/bin/torchrun" ]]; then
      echo "ERROR: torchrun resolved to '${RESOLVED_TORCHRUN}', expected '${PRIME_RL_DIR}/.venv/bin/torchrun'!" >&2
      exit 1
    fi
    set +e
    "${PRIME_RL_DIR}/.venv/bin/sft" @ "${SFT_TOML}" --run.name "${RUN_NAME}" ${SFT_EXTRA_ARGS[@]+"${SFT_EXTRA_ARGS[@]}"} 2>&1 | tee "${SFT_LOG}"
    exit "${PIPESTATUS[0]}"
  ) || SFT_RC=$?

  if [[ -n "${VRAM_MON_PID}" ]] && kill -0 "${VRAM_MON_PID}" 2>/dev/null; then
    kill "${VRAM_MON_PID}" 2>/dev/null || true
    wait "${VRAM_MON_PID}" 2>/dev/null || true
    VRAM_MON_PID=""
  fi

  TRAINER_LOG_FILE="$(latest_trainer_log "${SFT_START_EPOCH}" 2>/dev/null || true)"
  if [[ -n "${TRAINER_LOG_FILE}" && -f "${TRAINER_LOG_FILE}" ]]; then
    echo "=== Latest prime-rl trainer.log (${TRAINER_LOG_FILE}) ==="
    if [[ "${SFT_RC}" != "0" ]]; then
      tail -n 120 "${TRAINER_LOG_FILE}" || true
    else
      grep -E "Validation \| Step|Step [0-9]+ \||Peak Mem\.|Saving checkpoint|ERROR|Traceback" "${TRAINER_LOG_FILE}" | tail -n 60 || true
    fi
  fi

  if [[ "${SFT_RC}" != "0" ]]; then
    echo "ERROR: prime-rl SFT exited with code ${SFT_RC}." >&2
    exit "${SFT_RC}"
  fi

  if [[ -f "${VRAM_LOG}" ]]; then
    "${REPO_DIR}/.venv/bin/python" -c "
from pathlib import Path
rows = [ln.strip().split(',') for ln in Path('${VRAM_LOG}').read_text().splitlines() if ',' in ln]
if rows:
    peak = max(int(r[0].strip()) for r in rows)
    tot = int(rows[0][1].strip())
    print(f'Peak GPU VRAM observed during SFT: {peak/1024:.2f} GiB / {tot/1024:.2f} GiB ({peak} MiB)')
"
  fi
fi

# Extract trainer-logged validation losses cleanly (stripping ANSI escapes).
# prime-rl@ae84c92 writes trainer logs into logs/attempt_N/trainer.log, starts at Step 1, and
# validates BEFORE that step's optimizer.step():
#   - Untrained base loss logs as "Validation | Step 1 | Loss <X>"
#   - Post-step-1 weights (checkpoints/step_1) log as "Validation | Step 2 | Loss <X>"
extract_trainer_val_loss() {
  local step_num="$1"
  "${REPO_DIR}/.venv/bin/python" -c "
import re, sys
from pathlib import Path
candidates = []
if '${TRAINER_LOG_FILE}':
    candidates.append(Path('${TRAINER_LOG_FILE}'))
candidates.append(Path('${SFT_LOG}'))
for path in candidates:
    if not path.is_file():
        continue
    text = path.read_text(encoding='utf-8', errors='replace')
    clean = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text)
    matches = re.findall(r'Validation\s*\|\s*Step\s+${step_num}\s*\|\s*Loss\s+([0-9]+(?:\.[0-9]+)?)', clean)
    if matches:
        print(matches[-1])
        sys.exit(0)
sys.exit(1)
"
}

if [[ "${EVAL_ONLY_RESUME}" == "1" ]]; then
  VAL_LOSS_BASE="$(extract_trainer_val_loss 1 || true)"
  echo "EVAL_ONLY_RESUME=1: skipping mandatory Step 1 trainer-loss gate (parsed=${VAL_LOSS_BASE:-n/a}; using verified merge_parity_report.json)."
else
  VAL_LOSS_BASE="$(extract_trainer_val_loss 1)" || {
    echo "ERROR: Could not parse untrained base loss 'Validation | Step 1 | Loss <X>' from ${TRAINER_LOG_FILE:-$SFT_LOG}!" >&2
    exit 1
  }
  echo "Parsed trainer Step 1 (untrained base) validation loss: ${VAL_LOSS_BASE}"
fi

# Helper to verify serving assets (chat_template SHA-256 & generation_config.json == base)
verify_merged_serving_assets() {
  local model_dir="$1"
  PYTHONPATH="${REPO_DIR}/scripts" "${VLLM_VENV}/bin/python" -c "
import hashlib, json, sys
from pathlib import Path
from transformers import AutoTokenizer
import merge_and_verify_lora as mvl

merged_dir = Path('${model_dir}')
tok = AutoTokenizer.from_pretrained(str(merged_dir))
actual_sha = hashlib.sha256((tok.chat_template or '').encode('utf-8')).hexdigest()
base_gen_path = mvl.resolve_base_generation_config_path('Qwen/Qwen3.5-9B')
parity = mvl.verify_serving_parity_assets(
    merged_dir=merged_dir,
    base_generation_config_path=base_gen_path,
    actual_chat_template_sha=actual_sha,
    expected_chat_template_sha='${EXPECTED_CHAT_TEMPLATE_SHA256}',
)
print('Verified serving parity assets:', json.dumps(parity), file=sys.stderr)
print(actual_sha)
"
}

# Helper to start & stop vLLM on a merged standalone HF directory
start_vllm_for_dir() {
  local model_dir="$1"
  echo "Launching vLLM==${VLLM_VERSION} for ${model_dir} (log: ${VLLM_LOG})..."
  "${VLLM_VENV}/bin/vllm" serve "${model_dir}" \
    --host 127.0.0.1 --port "${VLLM_PORT}" \
    --max-model-len 49152 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    > "${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!

  local ready=0
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
      echo "vLLM READY after $((i * 5))s!"
      ready=1
      break
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "ERROR: vLLM exited unexpectedly! Last 40 log lines:" >&2
      tail -n 40 "${VLLM_LOG}" >&2 || true
      exit 1
    fi
    if (( i % 6 == 0 )); then
      echo "  ...still starting vLLM ($((i * 5))s elapsed; see ${VLLM_LOG})"
    fi
    sleep 5
  done
  if [[ "${ready}" != "1" ]]; then
    echo "ERROR: vLLM timed out after 900s! Last 40 log lines:" >&2
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
}

stop_vllm() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM server (pid=${VLLM_PID})..."
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
    sleep 3
  fi
}

# ---------------------------------------------------------------------------
# [6/7] Merge & verify relative LoRA parity for ALL checkpoints (step_80 & step_160)
#       BEFORE any evals. If either fails the relative 10% merge gate, STOP immediately.
# ---------------------------------------------------------------------------
for STEP in "${STEPS_TO_MERGE[@]}"; do
  CKPT_DIR="${RUN_DIR}/checkpoints/step_${STEP}"
  MAPPING_FILE="${CKPT_DIR}/trainer/mapping.json"
  if [[ ! -f "${MAPPING_FILE}" ]]; then
    echo "ERROR: Expected LoRA mapping file not found at ${MAPPING_FILE}!" >&2
    ls -la "${CKPT_DIR}" "${CKPT_DIR}/trainer" 2>/dev/null || true
    exit 1
  fi
  echo "Verified ${MAPPING_FILE} exists."

  MERGED_DIR="$(merged_dir_for_step "${STEP}")"

  # On resume (e.g., fallback EVAL_STEPS=80 or EVAL_ONLY_RESUME=1), reuse already-verified merged dir if parity passed
  REUSE_EXISTING_MERGE=0
  if [[ ( "${IS_RESUMING_VERSIONED}" == "1" || "${EVAL_ONLY_RESUME}" == "1" ) && "${FORCE_REMERGE}" != "1" && -f "${MERGED_DIR}/model.safetensors.index.json" && -f "${MERGED_DIR}/merge_parity_report.json" ]]; then
    if "${REPO_DIR}/.venv/bin/python" -c "
import json, sys
r = json.loads(open('${MERGED_DIR}/merge_parity_report.json').read())
sys.exit(0 if (r.get('parity_gate') or {}).get('passed') is True else 1)
"; then
      echo "[6/7] Reusing already-verified merged checkpoint at ${MERGED_DIR} (merge_parity_report.json passed=true)."
      REUSE_EXISTING_MERGE=1
    fi
  fi

  if [[ "${REUSE_EXISTING_MERGE}" == "0" ]]; then
    if [[ "${EVAL_ONLY_RESUME}" == "1" ]]; then
      echo "ERROR: EVAL_ONLY_RESUME=1 requires already-verified merge_parity_report.json (passed=true) at ${MERGED_DIR}; refusing to re-merge without prime-rl!" >&2
      exit 1
    fi
    TRAINER_LOSS_ARGS=()
    if [[ "${MODE}" == "smoke" ]]; then
      VAL_STEP_FOR_CKPT=$((STEP + 1))
      VAL_LOSS_CKPT="$(extract_trainer_val_loss "${VAL_STEP_FOR_CKPT}")" || {
        echo "ERROR: Could not parse 'Validation | Step ${VAL_STEP_FOR_CKPT} | Loss <X>' for checkpoints/step_${STEP} from ${SFT_LOG}!" >&2
        exit 1
      }
      echo "Parsed trainer Step ${VAL_STEP_FOR_CKPT} validation loss (exact match for checkpoints/step_${STEP}): ${VAL_LOSS_CKPT}"
      TRAINER_LOSS_ARGS=(
        --trainer-val-loss-step1 "${VAL_LOSS_BASE}"
        --trainer-val-loss-ckpt "${VAL_LOSS_CKPT}"
        --require-trainer-val-loss
      )
    else
      VAL_LOSS_CKPT="$(extract_trainer_val_loss "${STEP}" || true)"
      TRAINER_LOSS_ARGS=(
        --trainer-val-loss-step1 "${VAL_LOSS_BASE}"
        --trainer-loss-informational
      )
      if [[ -n "${VAL_LOSS_CKPT}" ]]; then
        echo "Parsed trainer Step ${STEP} validation loss (informational; pre-update step $((STEP - 1)) weights): ${VAL_LOSS_CKPT}"
        TRAINER_LOSS_ARGS+=(--trainer-val-loss-ckpt "${VAL_LOSS_CKPT}")
      fi
    fi

    echo "[6/7] Merging & verifying LoRA parity for step_${STEP} -> ${MERGED_DIR} (val=${VAL_JSONL_PATH})..."
    safe_rm_rf "${MERGED_DIR}"
    MERGE_RC=0
    PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" \
      "${PRIME_RL_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/merge_and_verify_lora.py" \
      --ckpt-dir "${CKPT_DIR}" \
      --base-model Qwen/Qwen3.5-9B \
      --val-jsonl "${VAL_JSONL_PATH}" \
      --output-dir "${MERGED_DIR}" \
      --max-merge-penalty-ratio "${MAX_MERGE_PENALTY_RATIO:-0.10}" \
      --loss-tol "${LOSS_TOL}" \
      --trainer-loss-tol "${TRAINER_LOSS_TOL}" \
      --expected-transformers-version "5.22.2" \
      "${TRAINER_LOSS_ARGS[@]}" || MERGE_RC=$?

    if [[ "${MERGE_RC}" != "0" ]]; then
      echo "=========================================================================" >&2
      echo "[STOP] Relative merge parity gate FAILED at step_${STEP} (exit=${MERGE_RC})!" >&2
      echo "Stopping BEFORE any vLLM val evals. Inspect & send:" >&2
      echo "  ${MERGED_DIR}/merge_parity_report.json" >&2
      echo "=========================================================================" >&2
      exit "${MERGE_RC}"
    fi
  fi

  echo "[6/7] Asserting chat_template SHA-256 & generation_config.json parity with base for ${MERGED_DIR}..."
  _VERIFIED_SHA="$(verify_merged_serving_assets "${MERGED_DIR}")"
  echo "  step_${STEP} serving assets OK (chat_template_sha256=${_VERIFIED_SHA})."
done

# ---------------------------------------------------------------------------
# [7/7] Evaluate STEPS_TO_EVAL (v2 default: step_160 ONLY) on val k=4
#       + optional disjoint train seeds 3000..3029 k=4 on the same vLLM server
# ---------------------------------------------------------------------------
for STEP in "${STEPS_TO_EVAL[@]}"; do
  MERGED_DIR="$(merged_dir_for_step "${STEP}")"
  OUT_DIR="$(val_out_dir_for_step "${STEP}")"
  CKPT_LABEL="$(ckpt_label_for_step "${STEP}")"
  mkdir -p "${OUT_DIR}"

  CHAT_TPL_SHA="$(verify_merged_serving_assets "${MERGED_DIR}")"

  echo "[7/7] Serving ${MERGED_DIR} via vLLM==${VLLM_VERSION} and evaluating val (${EVAL_COUNT} x ${EVAL_ROLLOUTS})..."
  start_vllm_for_dir "${MERGED_DIR}"

  VLLM_FLAGS_JSON="$(printf '["--host","127.0.0.1","--port","%s","--max-model-len","49152","--enable-auto-tool-choice","--tool-call-parser","qwen3_coder","--reasoning-parser","qwen3"]' "${VLLM_PORT}")"

  (
    cd "${REPO_DIR}"
    uv run python scripts/eval_stage3_checkpoint.py eval \
      --provider openai \
      --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
      --model "${MERGED_DIR}" \
      --checkpoint-label "${CKPT_LABEL}" \
      --split val \
      --difficulty messy_compound \
      --count "${EVAL_COUNT}" \
      --rollouts "${EVAL_ROLLOUTS}" \
      --enable-thinking \
      --max-tokens 8192 \
      --max-turns 28 \
      --max-tool-calls 55 \
      --concurrency "${CONCURRENCY}" \
      --vllm-version "${VLLM_VERSION}" \
      --vllm-launch-flags "${VLLM_FLAGS_JSON}" \
      --chat-template-sha256 "${CHAT_TPL_SHA}" \
      --resume \
      --out-dir "${OUT_DIR}"
  )

  # Verify recorded chat_template_sha256, print telemetry, and ensure a <10MB .json.gz exists
  "${REPO_DIR}/.venv/bin/python" -c "
import gzip, json, sys
from pathlib import Path
cands = sorted(
    [
        p for p in Path('${OUT_DIR}').glob('*.json*')
        if '.checkpoint.jsonl' not in p.name and (p.name.endswith('.json') or p.name.endswith('.json.gz'))
    ],
    key=lambda p: (p.stat().st_mtime, p.name),
)
assert cands, f'No output JSON found in ${OUT_DIR}'
p = cands[-1]
raw_bytes = gzip.open(p, 'rb').read() if p.suffix == '.gz' else p.read_bytes()
if p.suffix != '.gz':
    gz_path = p.with_name(p.name + '.gz')
    with gzip.open(gz_path, 'wb') as fh:
        fh.write(raw_bytes)
    print(f'Wrote gzipped archive: {gz_path} ({gz_path.stat().st_size / (1024*1024):.2f} MB)')
data = json.loads(raw_bytes.decode('utf-8'))
recorded_sha = (data.get('server_metadata') or {}).get('chat_template_sha256')
if recorded_sha != '${EXPECTED_CHAT_TEMPLATE_SHA256}':
    print(f'ERROR: output JSON chat_template_sha256={recorded_sha!r} != expected=${EXPECTED_CHAT_TEMPLATE_SHA256}!', file=sys.stderr)
    sys.exit(1)
sc = data['scenarios']
turns_total = 0
turns_with_reasoning = 0
total_tool_calls = 0
total_text_only_turns = 0
total_invalid_tool_calls = 0
submissions = 0
for row in sc:
    tm_agg = row.get('trajectory_metrics') or {}
    total_tool_calls += int(tm_agg.get('total_tool_calls', 0))
    total_text_only_turns += int(tm_agg.get('text_only_turns', 0))
    total_invalid_tool_calls += int(tm_agg.get('invalid_tool_calls', 0))
    if bool(tm_agg.get('submitted', False)):
        submissions += 1
    for tm in (row.get('turn_metadata') or []):
        turns_total += 1
        if str(tm.get('reasoning') or '').strip():
            turns_with_reasoning += 1
reasoning_rate = (turns_with_reasoning / turns_total) if turns_total > 0 else 0.0
print(
    f'Eval telemetry ({p.name}): rollouts={len(sc)}/{${EVAL_COUNT} * ${EVAL_ROLLOUTS}}, '
    f'submissions={submissions}/{len(sc)}, turns={turns_total}, '
    f'non_empty_reasoning={turns_with_reasoning}/{turns_total} ({reasoning_rate * 100:.1f}%), '
    f'total_tool_calls={total_tool_calls}, text_only_turns={total_text_only_turns}, '
    f'invalid_tool_calls={total_invalid_tool_calls}, chat_template_sha256={recorded_sha}'
)
if '${MODE}' == 'smoke':
    if len(sc) != ${EVAL_COUNT} * ${EVAL_ROLLOUTS} or turns_total == 0 or reasoning_rate < 0.90 or total_tool_calls == 0:
        print('ERROR: merged vLLM smoke gate failed!', file=sys.stderr)
        sys.exit(1)
    print('SMOKE GATE PASSED: >=90% reasoning turns and parsed tool calls verified on merged BF16 model!')
"

  # Disjoint train seeds 3000..3029 (k=4, 120 rollouts) while vLLM is already running
  if [[ "${RUN_TRAIN30_EVAL}" == "1" && "${MODE}" == "full" ]]; then
    TRAIN30_OUT_DIR="$(train30_out_dir_for_step "${STEP}")"
    mkdir -p "${TRAIN30_OUT_DIR}"
    echo "[7/7] Verifying SFT-vs-RL seed disjointness and evaluating ${CKPT_LABEL} on disjoint train seeds 3000..3029 (k=4) -> ${TRAIN30_OUT_DIR}..."
    (
      cd "${REPO_DIR}"
      PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" uv run python -c "
import json
from pathlib import Path
import verify_phase_d_preflight as pf
m = json.loads(Path('${DATASET_DIR}/manifest.json').read_text(encoding='utf-8'))
sft_tr = range(m['train']['seed_min'], m['train']['seed_max'] + 1)
sft_va = range(m['validation']['seed_min'], m['validation']['seed_max'] + 1)
res = pf.assert_sft_rl_seed_disjointness(sft_train_seeds=sft_tr, sft_val_seeds=sft_va, rl_train_seeds=range(3000, 3030))
print('Verified SFT-vs-RL seed disjointness:', json.dumps(res))
"
      uv run python scripts/eval_stage3_checkpoint.py eval \
        --provider openai \
        --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
        --model "${MERGED_DIR}" \
        --checkpoint-label "${CKPT_LABEL}_train30_fresh" \
        --split train \
        --difficulty messy_compound \
        --seed-start 3000 \
        --count 30 \
        --rollouts 4 \
        --enable-thinking \
        --max-tokens 8192 \
        --max-turns 28 \
        --max-tool-calls 55 \
        --concurrency "${CONCURRENCY}" \
        --vllm-version "${VLLM_VERSION}" \
        --vllm-launch-flags "${VLLM_FLAGS_JSON}" \
        --chat-template-sha256 "${CHAT_TPL_SHA}" \
        --resume \
        --out-dir "${TRAIN30_OUT_DIR}"
    )

    PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" "${REPO_DIR}/.venv/bin/python" -c "
import gzip, json, sys
from pathlib import Path
import verify_phase_d_preflight as pf

out_dir = Path('${TRAIN30_OUT_DIR}')
cands = sorted(
    [
        p for p in out_dir.glob('*.json*')
        if '.checkpoint.jsonl' not in p.name and (p.name.endswith('.json') or p.name.endswith('.json.gz'))
    ],
    key=lambda p: (p.stat().st_mtime, p.name),
)
assert cands, f'No output JSON found in {out_dir}'
p = cands[-1]
raw_bytes = gzip.open(p, 'rb').read() if p.suffix == '.gz' else p.read_bytes()
if p.suffix != '.gz':
    gz_path = p.with_name(p.name + '.gz')
    with gzip.open(gz_path, 'wb') as fh:
        fh.write(raw_bytes)
    print(f'Wrote gzipped archive: {gz_path} ({gz_path.stat().st_size / (1024*1024):.2f} MB)')
data = json.loads(raw_bytes.decode('utf-8'))
recorded_sha = (data.get('server_metadata') or {}).get('chat_template_sha256')
if recorded_sha != '${EXPECTED_CHAT_TEMPLATE_SHA256}':
    print(f'ERROR: train30 output JSON chat_template_sha256={recorded_sha!r} != expected=${EXPECTED_CHAT_TEMPLATE_SHA256}!', file=sys.stderr)
    sys.exit(1)
gv = pf.summarize_group_variance(data['scenarios'])
summary = {
    'source_json': str(p),
    'chat_template_sha256': recorded_sha,
    'rollouts': len(data['scenarios']),
    'group_variance': gv,
}
summary_path = Path('${RUN_ROOT}') / '${CKPT_LABEL}_train30_fresh_summary.json'
summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
print('Disjoint train 3000..3029 group variance summary:', json.dumps(summary, indent=2))
"
  fi

  stop_vllm
done

echo "=== Phase C (${MODE}, dataset_version=${DATASET_VERSION}) COMPLETE ==="
echo "SFT log: ${SFT_LOG}"
echo "Key artifact sizes (each < 10 MB individually):"
ls -lh "${SFT_LOG}" 2>/dev/null || true
for STEP in "${STEPS_TO_MERGE[@]}"; do
  ls -lh "$(merged_dir_for_step "${STEP}")/merge_parity_report.json" 2>/dev/null || true
done
for STEP in "${STEPS_TO_EVAL[@]}"; do
  ls -lh "$(val_out_dir_for_step "${STEP}")"/*.json* 2>/dev/null || true
  if [[ "${RUN_TRAIN30_EVAL}" == "1" && "${MODE}" == "full" ]]; then
    ls -lh "$(train30_out_dir_for_step "${STEP}")"/*.json* 2>/dev/null || true
  fi
done
echo "Workspace disk usage:"
df -h /workspace || true
