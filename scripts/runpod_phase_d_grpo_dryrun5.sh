#!/usr/bin/env bash
# CosmReg-Gym Stage 3 (Phase D) — 5-Step GRPO Dry-Run Launcher (`prime-rl@ae84c92`, 2x H100 80GB)
#
# Budget / Safety Guarantees:
# - Designed for 2x H100 80GB (`num_infer_gpus=1`, `num_train_gpus=1`), cap $6 / 60 min:
#   `MAX_RUNTIME_SECONDS=3600`, `AUTO_STOP_POD=1`.
# - Watchdog kills all descendant processes + the process group and calls `runpodctl stop pod`
#   directly (since bash defers TERM traps until foreground commands return).
# - Preflight BEFORE any install:
#     1. Confirms >= 2 GPUs visible via nvidia-smi, driver >= 580, CUDA >= 13.0.
#     2. Confirms nvcc + gcc + g++ present (mamba-ssm builds from source).
#     3. Confirms free disk on /root (>= 50 GiB) and /workspace (>= 20 GiB).
#     4. Confirms /workspace/merged/sft_v3_step160_bf16 exists AND its merge_parity_report.json
#        has `parity_gate.passed == true`.
# - Pinned stack verified BEFORE launching RL:
#     * `prime-rl@ae84c92` (`uv sync --extra gpu --extra flash-attn-3 --extra flash-attn --extra disagg`)
#     * `vllm==0.35.0`, `vllm-router==0.2.9`, and `transformers==5.22.2`
#     * Phase B chat_template SHA-256 (`a4aee8af...f715`) & generation_config parity
#     * `cosmreg-gym` native verifiers.v1 taskset installed editable (`--no-deps`)
#     * RLConfig schema validated: seeds 4000+ (`split="train"`), ZERO `ood_test`
# - Post-run:
#     * Runs Gate 2 live vLLM==0.35.0 logprob shift check on real step-1 rollouts (`step_0` vs `broadcasts/step_1`)
#     * Reports ALL 5 Part C gates + trainer tokens/s (`phase_d_dryrun5_gate_report.json`)
#     * Copies compact (<10 MB each) verification bundle to `/workspace/phase_d_dryrun5_upload/`
#     * Auto-stops pod (`STOPPED`, NOT terminated — click TERMINATE after downloading artifacts).
#
# Usage (2x H100 80GB pod, CUDA 13.2 PyTorch template, Container Disk >= 80 GB, /workspace mounted):
#   nohup bash -c 'curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/<COMMIT_SHA>/scripts/runpod_phase_d_grpo_dryrun5.sh | bash' > /workspace/phase_d_dryrun5.log 2>&1 &
#   tail -f /workspace/phase_d_dryrun5.log

set -euo pipefail

# Pinned revisions & invariants
PRIME_RL_REPO="${PRIME_RL_REPO:-https://github.com/PrimeIntellect-ai/prime-rl.git}"
PRIME_RL_COMMIT="${PRIME_RL_COMMIT:-ae84c92}"
COSMREG_REPO="${COSMREG_REPO:-https://github.com/snktd/cosmreg-gym.git}"
REPO_BRANCH="${REPO_BRANCH:-stage3-phase34}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-5.22.2}"
EXPECTED_CHAT_TEMPLATE_SHA256="${EXPECTED_CHAT_TEMPLATE_SHA256:-a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715}"

# Paths (force all cache dirs onto fast local /root disk; RunPod templates sometimes pre-set
# UV_CACHE_DIR=/workspace/.cache/uv on an Object Store FUSE mount where chmod fails with EPERM)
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
PERSIST_RUN_ROOT="${RUN_ROOT:-/workspace/runs/stage3}"
USE_LOCAL_RUN_DIR="${USE_LOCAL_RUN_DIR:-1}"
SHM_INIT_FREE_GB="$(df -BG --output=avail /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
CKPT_KEEP_LAST_OVERRIDE=""
if [[ "${USE_LOCAL_RUN_DIR}" == "1" && -n "${SHM_INIT_FREE_GB}" && "${SHM_INIT_FREE_GB}" -ge 140 ]]; then
  # On RunPod Object Store (FUSE.GEESEFS), writing one 18 GiB DCP checkpoint takes ~7 min
  # (5 steps x 7 min = 35 min wasted). Writing the 5-step dry run into /dev/shm RAM takes
  # ~3s per checkpoint and leaves >120 GiB RAM free; compact (<10 MB) logs/reports are saved
  # to /workspace/phase_d_dryrun5_upload/ both on completion and in cleanup().
  RUN_ROOT="/dev/shm/phase_d_runs"
elif [[ "${USE_LOCAL_RUN_DIR}" == "1" && -n "${SHM_INIT_FREE_GB}" && "${SHM_INIT_FREE_GB}" -ge 70 ]]; then
  # Smaller /dev/shm pod (70-139 GiB): still stay in RAM (never FUSE!), keep latest 1 ckpt
  # (~37 GiB peak during swap + 17.5 GiB staged model = ~55 GiB) and preserve the 170 MB
  # native broadcasts/step_1 via background snapshot.
  RUN_ROOT="/dev/shm/phase_d_runs"
  CKPT_KEEP_LAST_OVERRIDE="1"
else
  RUN_ROOT="${PERSIST_RUN_ROOT}"
fi
RUN_NAME="${RUN_NAME_OVERRIDE:-cosmreg-v024-grpo-qwen35-9b-lora-dryrun5}"
RUN_DIR="${RUN_ROOT}/${RUN_NAME}"
RL_TOML_REL="configs/stage3/rl_grpo_qwen3_5_9b_dryrun5.toml"
RL_LOG="${PERSIST_RUN_ROOT}/${RUN_NAME}_rl.log"
REPORT_JSON="${PERSIST_RUN_ROOT}/phase_d_dryrun5_gate_report.json"
SHIFT_JSON="${RUN_DIR}/step1_vllm_shift.json"
UPLOAD_DIR="${UPLOAD_DIR:-/workspace/phase_d_dryrun5_upload}"
VRAM_LOG="/tmp/phase_d_dryrun5_vram.log"

# Cap & preflight thresholds ($6 / 60 min on 2x H100)
MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-3600}"
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
GPU_HOURLY_RATE_USD="${GPU_HOURLY_RATE_USD:-6.00}"
MIN_GPUS="${MIN_GPUS:-2}"
MIN_DRIVER_MAJOR="${MIN_DRIVER_MAJOR:-580}"
MIN_CUDA_MAJOR="${MIN_CUDA_MAJOR:-13}"
MIN_ROOT_FREE_GB="${MIN_ROOT_FREE_GB:-50}"
MIN_WORKSPACE_FREE_GB="${MIN_WORKSPACE_FREE_GB:-20}"
ALLOW_EXISTING_RUN_DIR="${ALLOW_EXISTING_RUN_DIR:-0}"
STAGE_MODEL_LOCAL="${STAGE_MODEL_LOCAL:-1}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"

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
  if [[ -n "${STEP1_SNAP_PID}" ]] && kill -0 "${STEP1_SNAP_PID}" 2>/dev/null; then
    kill "${STEP1_SNAP_PID}" 2>/dev/null || true
    wait "${STEP1_SNAP_PID}" 2>/dev/null || true
  fi
  # Always persist compact logs & metrics from /dev/shm onto /workspace before pod stop
  if [[ -d "${RUN_DIR}" && -d "/workspace" ]]; then
    mkdir -p "${UPLOAD_DIR}" 2>/dev/null || true
    local latest_att
    latest_att="$(ls -dt "${RUN_DIR}"/logs/attempt_* 2>/dev/null | head -n 1 || true)"
    if [[ -n "${latest_att}" ]]; then
      for lf in trainer.log orchestrator.log inference.log router.log; do
        cp -f "${latest_att}/${lf}" "${UPLOAD_DIR}/${lf}" 2>/dev/null || true
      done
    fi
    cp -f "${RUN_DIR}/monitors/file/metrics.jsonl" "${UPLOAD_DIR}/metrics.jsonl" 2>/dev/null || true
    cp -f "${SHIFT_JSON}" "${UPLOAD_DIR}/step1_vllm_shift.json" 2>/dev/null || true
    cp -f "${RL_LOG}" "${UPLOAD_DIR}/rl_launch.log" 2>/dev/null || true
  fi
  echo "=== Final /workspace & /dev/shm disk usage ==="
  df -h /workspace /dev/shm || true
  if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID}..."
    if command -v runpodctl >/dev/null 2>&1; then
      runpodctl stop pod "${RUNPOD_POD_ID}" || true
      echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (GPU compute billing paused), NOT terminated."
      echo "           After retrieving ${UPLOAD_DIR}, click TERMINATE in the RunPod console to release storage."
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

# Prevent two copies of this launcher from colliding on /dev/shm or /root installs.
# On lock contention, disable AUTO_STOP_POD before exiting so the duplicate never stops the live run.
LOCK_FILE="/tmp/phase_d_dryrun5.lock"
if command -v flock >/dev/null 2>&1; then
  exec 9>"${LOCK_FILE}"
  if ! flock -n 9; then
    echo "ERROR: Another instance of runpod_phase_d_grpo_dryrun5.sh is already running (lock: ${LOCK_FILE}). Exiting duplicate without stopping pod." >&2
    AUTO_STOP_POD=0
    exit 1
  fi
fi

# Launch max-runtime watchdog immediately so even a hung foreground trainer/engine cannot burn idle GPU hours.
# Bash defers TERM traps until foreground commands exit, so the watchdog directly kills descendants +
# the process group and calls runpodctl stop pod itself.
if [[ "${MAX_RUNTIME_SECONDS}" -gt 0 ]]; then
  MAIN_PID="$$"
  MAIN_PGID="$(ps -o pgid= -p "${MAIN_PID}" 2>/dev/null | tr -d ' ' || true)"
  (
    exec 9>&- 2>/dev/null || true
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

    # Preserve compact logs/metrics from /dev/shm to /workspace before stopping the pod
    if [[ -d "/workspace" ]]; then
      mkdir -p "${UPLOAD_DIR}" 2>/dev/null || true
      wd_run="$(ls -dt "${RUN_ROOT}"/"${RUN_NAME}"* 2>/dev/null | head -n 1 || true)"
      if [[ -n "${wd_run}" && -d "${wd_run}" ]]; then
        wd_att="$(ls -dt "${wd_run}"/logs/attempt_* 2>/dev/null | head -n 1 || true)"
        if [[ -n "${wd_att}" ]]; then
          for lf in trainer.log orchestrator.log inference.log router.log; do
            cp -f "${wd_att}/${lf}" "${UPLOAD_DIR}/${lf}" 2>/dev/null || true
          done
        fi
        cp -f "${wd_run}/monitors/file/metrics.jsonl" "${UPLOAD_DIR}/metrics.jsonl" 2>/dev/null || true
      fi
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
fi

echo "=== CosmReg-Gym Stage 3 Phase D — 5-Step GRPO Dry-Run Launcher ==="
echo "cosmreg-gym branch=${REPO_BRANCH} | prime-rl commit=${PRIME_RL_COMMIT} | vLLM==${VLLM_VERSION}"
echo "MODEL_DIR=${MODEL_DIR} | RUN_DIR=${RUN_DIR} | MAX_RUNTIME_SECONDS=${MAX_RUNTIME_SECONDS}s | AUTO_STOP_POD=${AUTO_STOP_POD}"

# ---------------------------------------------------------------------------
# [0/5] Preflight checks BEFORE any install, clone, or model download
# ---------------------------------------------------------------------------
echo "[0/5] Running preflight checks (2 GPUs, driver/CUDA 13.0, nvcc/gcc, disk, sft_v3_step160_bf16 parity)..."
PREFLIGHT_FAIL=0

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
  echo "  Disk free: /root=${ROOT_FREE_GB:-0} GiB (min ${MIN_ROOT_FREE_GB} GiB) | /workspace=${WS_FREE_GB:-0} GiB (min ${MIN_WORKSPACE_FREE_GB} GiB)"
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

# 0e. Collision guard on dry-run output directory:
#     - Refuse to overwrite any run dir containing checkpoints/step_* unless ALLOW_EXISTING_RUN_DIR=1.
#     - If RUN_DIR exists with 0 checkpoints (a prior startup failure), auto-select a fresh
#       timestamped RUN_NAME so prime-rl's `validate_run_dir` never raises FileExistsError
#       and stale attempt logs never interleave with this run.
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
    echo "  NOTE: Prior 0-checkpoint run dir detected; switched to fresh RUN_NAME=${RUN_NAME} (RUN_DIR=${RUN_DIR})."
  fi
fi

if [[ "${PREFLIGHT_FAIL}" != "0" ]]; then
  echo "ERROR: Preflight failed before installing any packages. Aborting cleanly." >&2
  exit 1
fi
echo "Preflight PASSED."

mkdir -p "${HF_HOME}" "${PERSIST_RUN_ROOT}" "${RUN_ROOT}" "${UPLOAD_DIR}"

# ---------------------------------------------------------------------------
# [1/5] Setup uv & cosmreg-gym (@ stage3-phase34)
# ---------------------------------------------------------------------------
echo "[1/5] Setting up uv & cosmreg-gym (${REPO_DIR} @ ${REPO_BRANCH})..."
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
if [[ "${SKIP_INSTALL}" == "1" && -x "${REPO_DIR}/.venv/bin/python" ]]; then
  echo "  SKIP_INSTALL=1: reusing existing ${REPO_DIR}/.venv."
else
  (cd "${REPO_DIR}" && uv sync)
  rm -rf "${UV_CACHE_DIR}"
fi

# ---------------------------------------------------------------------------
# [2/5] Setup isolated prime-rl@ae84c92 (train + inference = vllm==0.35.0)
#       + editable cosmreg-gym & verifiers.v1 cosmreg_gym taskset
# ---------------------------------------------------------------------------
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

# Stage MODEL_DIR onto RAM (/dev/shm) or local NVMe (/root) so trainer + vLLM don't both
# random-mmap 17.5 GiB over FUSE.GEESEFS (/workspace), which takes ~60 min instead of ~10s.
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
echo "Effective SERVED_MODEL_DIR=${SERVED_MODEL_DIR}"

# ---------------------------------------------------------------------------
# [3/5] Pre-Launch Assertions: vllm==0.35.0, vllm-router, chat_template SHA,
#       RLConfig schema, seeds >= 4000 (no ood_test), and cosmreg-gym taskset
# ---------------------------------------------------------------------------
RL_TOML="${REPO_DIR}/${RL_TOML_REL}"
echo "[3/5] Verifying vllm==${VLLM_VERSION}, vllm-router, Phase B chat_template SHA, cosmreg-gym taskset, and RLConfig (${RL_TOML})..."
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
import hashlib, json, sys
from pathlib import Path
import torch, transformers, vllm
from transformers import AutoTokenizer
from pydantic_config import cli
from prime_rl.configs.entrypoints.rl import RLConfig
from verifiers.v1.utils.loaders import import_taskset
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

# 2. Assert verifiers.v1 discovers cosmreg-gym taskset cleanly
ts_cls = import_taskset('cosmreg-gym')
print('Verified verifiers.v1 taskset plugin:', ts_cls)

# 3. Parse RLConfig under prime-rl@ae84c92 schema & enforce strict seed / model / GPU invariants
toml_path = Path('${RL_TOML}')
assert toml_path.is_file(), f'Missing RL TOML: {toml_path}'
argv = ['rl', '@', str(toml_path), '--output-dir', '${RUN_ROOT}', '--model.name', '${SERVED_MODEL_DIR}', '--run.name', '${RUN_NAME}', '--no-dashboard']
if '${CKPT_KEEP_LAST_OVERRIDE}':
    argv.extend(['--ckpt.keep-last', '${CKPT_KEEP_LAST_OVERRIDE}'])
sys.argv = argv
rc = cli(RLConfig)
assert rc.mode == 'rl', f'Expected mode=rl, got {rc.mode}'
assert rc.max_steps == 5, f'Expected max_steps=5 for dryrun5, got {rc.max_steps}'
assert rc.model.name == '${SERVED_MODEL_DIR}', f'Expected model.name=${SERVED_MODEL_DIR}, got {rc.model.name}'
assert str(rc.output_dir) == '${RUN_ROOT}', f'Expected output_dir=${RUN_ROOT}, got {rc.output_dir}'
assert str(rc.run_dir) == '${RUN_DIR}', f'Expected run_dir=${RUN_DIR}, got {rc.run_dir}'
assert rc.deployment.gpus_per_node == 2 and rc.deployment.num_train_gpus == 1 and rc.deployment.num_infer_gpus == 1
assert rc.trainer.model.compile is None, f'Expected compile=None, got {rc.trainer.model.compile!r}'
assert rc.trainer.model.lora is not None and rc.trainer.model.lora.merge_for_inference is False
assert rc.weight_broadcast.type == 'filesystem'
assert not rc.orchestrator.eval, 'Dry-run must not run evals (no ood_test)!'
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
disjoint = pf.assert_sft_rl_seed_disjointness(
    sft_train_seeds=range(pf.SFT_TRAIN_MAX_SEED + 1),
    sft_val_seeds=range(pf.SFT_VAL50_SEED_MIN, pf.SFT_VAL50_SEED_MAX + 1),
    rl_train_seeds=range(ts_cfg.start_index, ts_cfg.start_index + ts_cfg.num_examples),
)
assert not (set(range(3000, 3030)) & set(range(ts_cfg.start_index, ts_cfg.start_index + ts_cfg.num_examples)))
inf_cfg = rc.resolved_inference()
print('Resolved RLConfig verified:', json.dumps({
    'run_name': rc.run.name,
    'run_dir': str(rc.run_dir),
    'model_name': rc.model.name,
    'max_steps': rc.max_steps,
    'ckpt_keep_last': rc.ckpt.keep_last if rc.ckpt is not None else None,
    'seq_len': rc.seq_len,
    'batch_size': rc.orchestrator.batch_size,
    'group_size': rc.orchestrator.train.group_size,
    'max_staleness': rc.orchestrator.max_staleness,
    'strict_staleness': rc.orchestrator.strict_staleness,
    'lr': rc.trainer.optim.lr,
    'loss': rc.trainer.loss.type,
    'seed_start': ts_cfg.start_index,
    'num_examples': ts_cfg.num_examples,
    'split': ts_cfg.split,
    'infer_enable_lora': inf_cfg.vllm.enable_lora,
    'disjoint': disjoint,
}, indent=2))
"

# Exercise full `rl --dry-run` config materialization into /tmp (zero impact on /workspace)
TMP_RL_DRY="$(mktemp -d /tmp/rl_dryrun_preflight.XXXXXX)"
(
  cd "${PRIME_RL_DIR}"
  export VIRTUAL_ENV="${PRIME_RL_DIR}/.venv"
  export PATH="${PRIME_RL_DIR}/.venv/bin:${PATH}"
  DRY_EXTRA_ARGS=()
  if [[ -n "${CKPT_KEEP_LAST_OVERRIDE}" ]]; then
    DRY_EXTRA_ARGS+=(--ckpt.keep-last "${CKPT_KEEP_LAST_OVERRIDE}")
  fi
  "${PRIME_RL_DIR}/.venv/bin/rl" @ "${RL_TOML}" --model.name "${SERVED_MODEL_DIR}" --output-dir "${TMP_RL_DRY}" --run.name drycheck --no-dashboard "${DRY_EXTRA_ARGS[@]}" --dry-run
)
rm -rf "${TMP_RL_DRY}"
echo "Verified prime-rl --dry-run config materialization end-to-end."

# ---------------------------------------------------------------------------
# [4/5] Launch 5-Step GRPO Dry Run + Continuous Per-GPU VRAM Monitor
# ---------------------------------------------------------------------------
echo "[4/5] Launching prime-rl 5-step GRPO dry run (${RL_TOML}, output_dir=${RUN_ROOT}, model=${SERVED_MODEL_DIR}, run.name=${RUN_NAME}) -> ${RL_LOG}..."
rm -f "${VRAM_LOG}"
(
  exec 9>&- 2>/dev/null || true
  while true; do
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits >> "${VRAM_LOG}" 2>/dev/null || true
    sleep 2
  done
) &
VRAM_MON_PID=$!

# Snapshot native `broadcasts/step_1` (170 MB PEFT adapter) as soon as `.finished` appears,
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
  if [[ -n "${CKPT_KEEP_LAST_OVERRIDE}" ]]; then
    RL_EXTRA_ARGS+=(--ckpt.keep-last "${CKPT_KEEP_LAST_OVERRIDE}")
  fi
  set +e
  "${PRIME_RL_DIR}/.venv/bin/rl" @ "${RL_TOML}" --output-dir "${RUN_ROOT}" --model.name "${SERVED_MODEL_DIR}" --run.name "${RUN_NAME}" --no-dashboard "${RL_EXTRA_ARGS[@]}" 2>&1 | tee "${RL_LOG}"
  exit "${PIPESTATUS[0]}"
) || RL_RC=$?

if [[ -n "${VRAM_MON_PID}" ]] && kill -0 "${VRAM_MON_PID}" 2>/dev/null; then
  kill "${VRAM_MON_PID}" 2>/dev/null || true
  wait "${VRAM_MON_PID}" 2>/dev/null || true
  VRAM_MON_PID=""
fi
if [[ -n "${STEP1_SNAP_PID:-}" ]] && kill -0 "${STEP1_SNAP_PID}" 2>/dev/null; then
  kill "${STEP1_SNAP_PID}" 2>/dev/null || true
  wait "${STEP1_SNAP_PID}" 2>/dev/null || true
  STEP1_SNAP_PID=""
fi

echo "=== prime-rl dryrun5 exited with code ${RL_RC} ==="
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
  echo "ERROR: prime-rl 5-step GRPO dry run failed (exit=${RL_RC})." >&2
  exit "${RL_RC}"
fi

# Give GPU processes a few seconds to release memory before live Gate 2 vLLM shift check
sleep 5

# ---------------------------------------------------------------------------
# [5/5] Gate 2 Live vLLM Shift Check + Full 5-Gate Report (+ Trainer Tokens/s)
# ---------------------------------------------------------------------------
echo "[5/5] Running Gate 2 live vLLM==${VLLM_VERSION} step_1 (& latest broadcast) logprob shift check & all 5 Part C dry-run gates..."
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
    echo "WARNING: vllm-shift-check exited non-zero; continuing to assemble full gate report." >&2
  fi
else
  echo "WARNING: Neither step_1 checkpoint/broadcast nor any surviving broadcast adapter was found!" >&2
fi

VERIFY_RC=0
PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" \
  "${PRIME_RL_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/verify_phase_d_dryrun5.py" \
    --run-dir "${RUN_DIR}" \
    --vram-log "${VRAM_LOG}" \
    --gpu-hourly-rate-usd "${GPU_HOURLY_RATE_USD}" \
    --out-json "${REPORT_JSON}" \
    "${SHIFT_ARGS[@]}" || VERIFY_RC=$?

# Stage clean individual (<10 MB) artifacts for upload/external audit
echo "Staging compact (<10 MB) dry-run artifacts into ${UPLOAD_DIR}..."
cp -f "${REPORT_JSON}" "${UPLOAD_DIR}/phase_d_dryrun5_gate_report.json" 2>/dev/null || true
cp -f "${SHIFT_JSON}" "${UPLOAD_DIR}/step1_vllm_shift.json" 2>/dev/null || true
cp -f "${RUN_DIR}/monitors/file/metrics.jsonl" "${UPLOAD_DIR}/metrics.jsonl" 2>/dev/null || true
if [[ -n "${LATEST_ATTEMPT}" ]]; then
  cp -f "${LATEST_ATTEMPT}/trainer.log" "${UPLOAD_DIR}/trainer.log" 2>/dev/null || true
  cp -f "${LATEST_ATTEMPT}/orchestrator.log" "${UPLOAD_DIR}/orchestrator.log" 2>/dev/null || true
  cp -f "${LATEST_ATTEMPT}/inference.log" "${UPLOAD_DIR}/inference.log" 2>/dev/null || true
  cp -f "${LATEST_ATTEMPT}/router.log" "${UPLOAD_DIR}/router.log" 2>/dev/null || true
fi
# Save a compact gzipped 20-rollout sample from traces/stream so reviewer can independently replay Gate 4
PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" "${PRIME_RL_DIR}/.venv/bin/python" -c "
import gzip, json
from pathlib import Path
import verify_phase_d_dryrun5 as dr5
rows = dr5.load_trace_records(Path('${TRACES_STREAM_DIR}'))
out_p = Path('${UPLOAD_DIR}/traces_sample20.jsonl.gz')
with gzip.open(out_p, 'wt', encoding='utf-8') as fh:
    for r in rows[:20]:
        fh.write(json.dumps(r) + '\n')
print(f'Staged {min(20, len(rows))} traces (of {len(rows)} total) -> {out_p} ({out_p.stat().st_size / 1024:.1f} KB)')
" || true

echo "=== Phase D 5-Step GRPO Dry-Run Artifacts (${UPLOAD_DIR}) ==="
ls -lh "${UPLOAD_DIR}" || true

if [[ "${VERIFY_RC}" != "0" ]]; then
  echo "ERROR: One or more Part C dry-run gates FAILED (verify exit=${VERIFY_RC}). Inspect ${REPORT_JSON}." >&2
  exit "${VERIFY_RC}"
fi
echo "=== ALL 5 PART C DRY-RUN GATES PASSED! ==="
