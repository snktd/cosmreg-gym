#!/usr/bin/env bash
# CosmReg-Gym Stage 3 (Phase C) — Single-Session Step-2 Parity & vLLM Smoke Verification ($3 Fresh / $2 Warm Cap)
#
# Executes the exact 4-step verification sequence on the already-saved smoke run
# (`cosmreg-v024-sft-qwen35-9b-lora-smoke2-20261221_220841`) in one auto-stopping 1x H100 session:
#   1. Resume from checkpoints/step_2 (max_steps=3, [resume] step=2, no [ckpt] save) to log
#      `Validation | Step 3 | Loss X` (pre-update = exact checkpoints/step_2 weights).
#   2. Merge checkpoints/step_2 (preserving native base HF dtypes for all 48 FP32 non-LoRA tensors)
#      and run full 50-row HF base / BF16 hooks / merged parity inside /root/prime-rl/.venv
#      (asserting exact transformers==5.22.2) with the relative 10% merge-penalty gate.
#   3. Compare trainer(step_2) vs. HF BF16 hooks vs. merged:
#      - If |trainer(step_2) - hooks| > 0.01, re-run Step 1 validation on checkpoints/step_2 with
#        torch.compile disabled (compile = "None") and report BOTH numbers.
#      - If trainer(step_2) does not reconcile within 0.01 (or is higher/unrelated to hooks),
#        STOP cleanly without launching vLLM.
#   4. If Step 3 clears AND relative 10% merge gate passes: serve merged step_2 via vLLM==0.35.0
#      and run 5 val seeds x 4 rollouts verifying non-empty `<think>` reasoning & parsed tool calls.
#
# Usage on a 1x H100 80GB pod (CUDA 13.2 PyTorch template, 80 GB container disk, Object Store at /workspace):
#   nohup bash -c 'curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/stage3-phase34/scripts/runpod_verify_step2_parity.sh | bash' > /workspace/step2_verify.log 2>&1 &
#   tail -f /workspace/step2_verify.log

set -euo pipefail

PRIME_RL_REPO="${PRIME_RL_REPO:-https://github.com/PrimeIntellect-ai/prime-rl.git}"
PRIME_RL_COMMIT="${PRIME_RL_COMMIT:-ae84c92}"
EXPECTED_TRANSFORMERS_VERSION="${EXPECTED_TRANSFORMERS_VERSION:-5.22.2}"
COSMREG_REPO="${COSMREG_REPO:-https://github.com/snktd/cosmreg-gym.git}"
REPO_BRANCH="${REPO_BRANCH:-stage3-phase34}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"

REPO_DIR="${REPO_DIR:-/root/cosmreg-gym}"
PRIME_RL_DIR="${PRIME_RL_DIR:-/root/prime-rl}"
VLLM_VENV="${VLLM_VENV:-/root/vllm-env}"
HF_HOME="${HF_HOME_OVERRIDE:-/root/hf_cache}"

RUN_ROOT="${RUN_ROOT:-/workspace/runs/stage3}"
RUN_NAME="${RUN_NAME:-cosmreg-v024-sft-qwen35-9b-lora-smoke2-20261221_220841}"
RUN_DIR="${RUN_ROOT}/${RUN_NAME}"
MERGED_DIR="${MERGED_DIR:-/workspace/merged/sft_smoke_step2_bf16}"
OUT_DIR="${OUT_DIR:-/workspace/results/stage3/sft_smoke_step2_val5x4}"
SUMMARY_JSON="${SUMMARY_JSON:-${RUN_ROOT}/step2_verification_summary.json}"

VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_LOG="${VLLM_LOG:-/tmp/vllm_step2_verify.log}"
CONCURRENCY="${CONCURRENCY:-12}"
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
SKIP_PARITY="${SKIP_PARITY:-0}"
MAX_MERGE_PENALTY_RATIO="${MAX_MERGE_PENALTY_RATIO:-0.10}"
TRAINER_BASE_LOSS="${TRAINER_BASE_LOSS:-0.5601}"
EXPECTED_CHAT_TEMPLATE_SHA256="${EXPECTED_CHAT_TEMPLATE_SHA256:-a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715}"
# Default cap: 1800s (~$1.50) for Step-4-only vLLM smoke (SKIP_PARITY=1, covers fresh vLLM install);
# 3600s (~$3) on a fresh full run; 2400s (~$2) if /root already has prime-rl and Qwen3.5-9B cached.
if [[ -z "${MAX_RUNTIME_SECONDS:-}" ]]; then
  if [[ "${SKIP_PARITY}" == "1" ]]; then
    MAX_RUNTIME_SECONDS=1800
  elif [[ -x "${PRIME_RL_DIR}/.venv/bin/sft" && -d "${HF_HOME}/hub/models--Qwen--Qwen3.5-9B" ]]; then
    MAX_RUNTIME_SECONDS=2400
  else
    MAX_RUNTIME_SECONDS=3600
  fi
fi

export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export UV_CACHE_DIR="/root/.cache/uv"
export UV_LINK_MODE="copy"
export HF_HOME

VLLM_PID=""
WATCHDOG_PID=""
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
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM server (pid=${VLLM_PID})..."
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi

  echo "=== Final /workspace disk usage ==="
  df -h /workspace || true

  if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID}..."
    runpodctl stop pod "${RUNPOD_POD_ID}" || true
    echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (GPU compute billing paused), NOT terminated."
    echo "After reviewing results, click TERMINATE in the RunPod console to release container storage."
  fi
}
trap cleanup EXIT
trap 'echo "Received termination signal; running cleanup..." >&2; exit 143' TERM INT

if [[ "${MAX_RUNTIME_SECONDS}" -gt 0 ]]; then
  MAIN_PID=$$
  MAIN_PGID="$(ps -o pgid= -p "${MAIN_PID}" 2>/dev/null | tr -d ' ' || true)"
  (
    sleep "${MAX_RUNTIME_SECONDS}" &
    SLEEP_PID=$!
    trap 'kill -TERM "${SLEEP_PID}" 2>/dev/null || true; exit 0' TERM INT
    wait "${SLEEP_PID}" || exit 0

    # Watchdog fired! Ignore TERM/INT/HUP so killing the process group does NOT kill us.
    # Bash defers TERM traps until foreground commands exit, so the watchdog must directly
    # terminate descendants + the process group and call runpodctl stop pod itself.
    trap '' TERM INT HUP
    WD_PID="${BASHPID}"
    echo "WATCHDOG: Session exceeded ${MAX_RUNTIME_SECONDS}s cap; killing process group and stopping pod..." >&2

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

    echo "=== Watchdog /workspace disk usage ===" >&2
    df -h /workspace >&2 || true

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

echo "=== CosmReg-Gym Step-2 Parity & vLLM Smoke Verification (SKIP_PARITY=${SKIP_PARITY}) ==="
echo "RUN_DIR=${RUN_DIR}"
echo "MERGED_DIR=${MERGED_DIR} | OUT_DIR=${OUT_DIR}"
echo "PRIME_RL=${PRIME_RL_COMMIT} (expected transformers==${EXPECTED_TRANSFORMERS_VERSION}) | vLLM=${VLLM_VERSION}"
echo "WATCHDOG=${MAX_RUNTIME_SECONDS}s | AUTO_STOP_POD=${AUTO_STOP_POD}"

echo "=== Initial disk usage ==="
df -h /root /workspace || true

# ---------------------------------------------------------------------------
# [0/4] Preflight checks (before any install)
# ---------------------------------------------------------------------------
echo "[0/4] Running preflight checks..."
PREFLIGHT_FAIL=0

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: nvidia-smi not found." >&2
  PREFLIGHT_FAIL=1
else
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi

if [[ "${SKIP_PARITY}" == "1" ]]; then
  if [[ ! -f "${MERGED_DIR}/model.safetensors.index.json" ]]; then
    echo "PREFLIGHT FAIL: SKIP_PARITY=1 requires existing ${MERGED_DIR}/model.safetensors.index.json!" >&2
    PREFLIGHT_FAIL=1
  fi
  if [[ ! -f "${SUMMARY_JSON}" ]]; then
    echo "PREFLIGHT FAIL: SKIP_PARITY=1 requires existing ${SUMMARY_JSON}!" >&2
    PREFLIGHT_FAIL=1
  fi
else
  if [[ ! -f "${RUN_DIR}/checkpoints/step_2/trainer/mapping.json" ]]; then
    echo "PREFLIGHT FAIL: Missing ${RUN_DIR}/checkpoints/step_2/trainer/mapping.json! Is /workspace mounted?" >&2
    PREFLIGHT_FAIL=1
  fi

  if [[ ! -x "${PRIME_RL_DIR}/.venv/bin/sft" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
      echo "PREFLIGHT FAIL: nvcc not found (required for fresh prime-rl install)." >&2
      PREFLIGHT_FAIL=1
    fi
    if ! command -v gcc >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
      echo "PREFLIGHT FAIL: gcc/g++ not found (required for fresh prime-rl install)." >&2
      PREFLIGHT_FAIL=1
    fi
    ROOT_FREE_GB="$(df -BG --output=avail /root | tail -n 1 | tr -dc '0-9')"
    if (( ROOT_FREE_GB < 50 )); then
      echo "PREFLIGHT FAIL: /root free space is ${ROOT_FREE_GB} GiB (< 50 GiB required for fresh install)." >&2
      PREFLIGHT_FAIL=1
    fi
  fi
fi

if [[ "${PREFLIGHT_FAIL}" != "0" ]]; then
  echo "ERROR: Preflight failed. Aborting cleanly." >&2
  exit 1
fi
echo "Preflight PASSED."

mkdir -p "${HF_HOME}" "${RUN_ROOT}" "$(dirname "${MERGED_DIR}")" "${OUT_DIR}"

# ---------------------------------------------------------------------------
# Setup CosmReg-Gym (+ pinned prime-rl@ae84c92 when SKIP_PARITY=0)
# ---------------------------------------------------------------------------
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
  if [[ "${SKIP_PARITY}" != "1" ]]; then
    uv run python scripts/export_stage3_sft_qwen35.py \
      --out-dir data_rl/stage3/sft_qwen35_reasoning \
      --verify-expected-sha256
  fi
)
rm -rf "${UV_CACHE_DIR}"

if [[ "${SKIP_PARITY}" != "1" ]]; then
if [[ ! -d "${PRIME_RL_DIR}/.git" ]]; then
  git clone "${PRIME_RL_REPO}" "${PRIME_RL_DIR}"
fi
git -C "${PRIME_RL_DIR}" fetch --all --tags
git -C "${PRIME_RL_DIR}" checkout "${PRIME_RL_COMMIT}"
ACTUAL_PRIME_HEAD="$(git -C "${PRIME_RL_DIR}" rev-parse HEAD)"
if [[ "${ACTUAL_PRIME_HEAD}" != "${PRIME_RL_COMMIT}"* ]]; then
  echo "ERROR: prime-rl HEAD '${ACTUAL_PRIME_HEAD}' != '${PRIME_RL_COMMIT}'!" >&2
  exit 1
fi
echo "Verified prime-rl HEAD=${ACTUAL_PRIME_HEAD}"

if [[ ! -x "${PRIME_RL_DIR}/.venv/bin/sft" ]]; then
  (
    cd "${PRIME_RL_DIR}"
    GIT_CONFIG_COUNT=1 \
    GIT_CONFIG_KEY_0="url.https://github.com/.insteadOf" \
    GIT_CONFIG_VALUE_0="git@github.com:" \
    git submodule update --init -- deps/verifiers deps/renderers deps/prime-envs deps/pydantic-config
    uv sync --extra train --extra flash-attn-3 --extra flash-attn
  )
  rm -rf "${UV_CACHE_DIR}"
fi

# Assert trainer venv exact transformers version
"${PRIME_RL_DIR}/.venv/bin/python" -c "
import sys, torch, transformers, safetensors, datasets, renderers, prime_rl
print(f'Verified prime-rl venv: python={sys.executable} torch={torch.__version__} transformers={transformers.__version__}')
assert transformers.__version__ == '${EXPECTED_TRANSFORMERS_VERSION}', (
    f'Expected transformers==${EXPECTED_TRANSFORMERS_VERSION}, got {transformers.__version__}'
)
"

# Helper: write resume TOML for checkpoints/step_2 -> Step 3 pre-update validation (no [ckpt] save!)
write_resume_toml() {
  local out_toml="$1"
  local disable_compile="$2"
  cat > "${out_toml}" <<EOF
mode = "sft"
max_steps = 3
output_dir = "${RUN_ROOT}"

[run]
name = "${RUN_NAME}"

[resume]
step = 2

[deployment]
type = "single_node"
num_train_gpus = 1

[model]
name = "Qwen/Qwen3.5-9B"
fused_lm_head_token_chunk_size = 4096
$(if [[ "${disable_compile}" == "1" ]]; then echo 'compile = "None"'; fi)

[model.ac]
mode = "full"

[model.lora]
rank = 32
alpha = 64.0
dropout = 0.0
target_modules = [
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
]

[renderer]
name = "qwen3.5"
enable_thinking = true

[optim]
type = "adamw"
lr = 1e-4
weight_decay = 0.01
max_norm = 1.0

[scheduler]
type = "cosine"
warmup_steps = 1
min_lr = 1e-5

[data]
seq_len = 32768
batch_size = 4
micro_batch_size = 1
shuffle = true
seed = 42

[[data.source]]
name = "cosmreg-sft-500"
dataset = "${REPO_DIR}/data_rl/stage3/sft_qwen35_reasoning"
split = "train"

[val]
interval = 1
eval_on_start = true

[val.data]
seq_len = 32768
batch_size = 1
micro_batch_size = 1
shuffle = false

[[val.data.source]]
name = "cosmreg-sft-val-50"
dataset = "${REPO_DIR}/data_rl/stage3/sft_qwen35_reasoning"
split = "validation"
EOF
}

run_trainer_step2_val() {
  local label="$1"
  local disable_compile="$2"
  local toml_path="/tmp/smoke_resume_step2_${label}.toml"
  local log_path="/tmp/sft_resume_step2_${label}.log"
  write_resume_toml "${toml_path}" "${disable_compile}"

  local start_epoch
  start_epoch="$(date +%s)"
  echo "Launching prime-rl 1-step resume validation (${label}, disable_compile=${disable_compile})..." >&2
  (
    cd "${PRIME_RL_DIR}"
    export VIRTUAL_ENV="${PRIME_RL_DIR}/.venv"
    export PATH="${PRIME_RL_DIR}/.venv/bin:${PATH}"
    RESOLVED_TORCHRUN="$(command -v torchrun)"
    if [[ "${RESOLVED_TORCHRUN}" != "${PRIME_RL_DIR}/.venv/bin/torchrun" ]]; then
      echo "ERROR: torchrun resolved to '${RESOLVED_TORCHRUN}'!" >&2
      exit 1
    fi
    set +e
    "${PRIME_RL_DIR}/.venv/bin/sft" @ "${toml_path}" 2>&1 | tee "${log_path}" >&2
    exit "${PIPESTATUS[0]}"
  )

  # Find newest attempt_*/trainer.log written during this run and parse Validation | Step 3 | Loss X
  "${REPO_DIR}/.venv/bin/python" -c "
import re, sys
from pathlib import Path
logs_dir = Path('${RUN_DIR}') / 'logs'
cands = []
for p in logs_dir.glob('attempt_*/trainer.log'):
    st = p.stat()
    if st.st_mtime + 2 < ${start_epoch}:
        continue
    m = re.search(r'attempt_(\d+)$', p.parent.name)
    cands.append((int(m.group(1)) if m else 0, st.st_mtime, p))
assert cands, f'No fresh trainer.log found under {logs_dir} since ${start_epoch}'
cands.sort()
log_p = cands[-1][2]
text = re.sub(r'\x1b\[[0-9;]*m', '', log_p.read_text(encoding='utf-8', errors='replace'))
for ln in text.splitlines():
    if any(k in ln for k in ('Validation | Step', 'Step 3 |', 'Resuming from step', 'compile=')):
        print('  [trainer]', ln, file=sys.stderr)
matches = re.findall(r'Validation\s*\|\s*Step\s+3\s*\|\s*Loss\s+([0-9]+(?:\.[0-9]+)?)', text)
if not matches:
    print(f'ERROR: Could not parse Validation | Step 3 | Loss from {log_p}', file=sys.stderr)
    sys.exit(1)
print(matches[-1])
"
}

# ---------------------------------------------------------------------------
# [1/4] Trainer validation on checkpoints/step_2 (compile=ON)
# ---------------------------------------------------------------------------
echo "[1/4] Running trainer validation on checkpoints/step_2 (compile=ON, max_steps=3, [resume] step=2)..."
TRAINER_STEP2_COMPILE_ON="$(run_trainer_step2_val "compile_on" "0")"
echo ">>> trainer(step_2, compile=ON) Validation | Step 3 | Loss = ${TRAINER_STEP2_COMPILE_ON}"

# ---------------------------------------------------------------------------
# [2/4] Merge checkpoints/step_2 + full 50-row HF parity inside /root/prime-rl/.venv
# ---------------------------------------------------------------------------
echo "[2/4] Merging checkpoints/step_2 -> ${MERGED_DIR} & running full 50-row HF parity (transformers==${EXPECTED_TRANSFORMERS_VERSION})..."
rm -rf "${MERGED_DIR}"
MERGE_RC=0
PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" \
  "${PRIME_RL_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/merge_and_verify_lora.py" \
  --ckpt-dir "${RUN_DIR}/checkpoints/step_2" \
  --base-model Qwen/Qwen3.5-9B \
  --val-jsonl "${REPO_DIR}/data_rl/stage3/sft_qwen35_reasoning/validation.jsonl" \
  --output-dir "${MERGED_DIR}" \
  --max-merge-penalty-ratio "${MAX_MERGE_PENALTY_RATIO}" \
  --expected-transformers-version "${EXPECTED_TRANSFORMERS_VERSION}" \
  --trainer-val-loss-step1 "${TRAINER_BASE_LOSS}" \
  --trainer-val-loss-ckpt "${TRAINER_STEP2_COMPILE_ON}" \
  --trainer-loss-informational || MERGE_RC=$?
if [[ ! -f "${MERGED_DIR}/merge_parity_report.json" ]]; then
  echo "ERROR: merge_and_verify_lora.py failed before writing merge_parity_report.json (rc=${MERGE_RC})!" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# [3/4] Compare trainer(step_2) vs. HF BF16 hooks vs. merged (with compile=OFF branch if > 0.01)
# ---------------------------------------------------------------------------
echo "[3/4] Evaluating trainer(step_2) vs. HF BF16 hooks vs. merged decision gate..."
NEED_COMPILE_OFF="$("${REPO_DIR}/.venv/bin/python" -c "
import json
r = json.loads(open('${MERGED_DIR}/merge_parity_report.json').read())
g = r['parity_gate']
diff = abs(float('${TRAINER_STEP2_COMPILE_ON}') - float(g['adapter_val_loss']))
print('1' if diff > 0.01 else '0')
")"

TRAINER_STEP2_COMPILE_OFF="null"
if [[ "${NEED_COMPILE_OFF}" == "1" ]]; then
  echo "|trainer(step_2, compile=ON) - HF hooks| > 0.01 -> re-running Step 1 validation on checkpoints/step_2 with torch.compile DISABLED..."
  TRAINER_STEP2_COMPILE_OFF="$(run_trainer_step2_val "compile_off" "1")"
  echo ">>> trainer(step_2, compile=OFF) Validation | Step 3 | Loss = ${TRAINER_STEP2_COMPILE_OFF}"
fi

DECISION="$("${REPO_DIR}/.venv/bin/python" -c "
import json, sys
from pathlib import Path

rep = json.loads(Path('${MERGED_DIR}/merge_parity_report.json').read_text(encoding='utf-8'))
g = rep['parity_gate']
ms = rep['merge_summary']
env = rep['runtime_env']

base_loss = float(g['base_val_loss'])
hooks_loss = float(g['adapter_val_loss'])
merged_loss = float(g['merged_val_loss'])
t_on = float('${TRAINER_STEP2_COMPILE_ON}')
t_off = None if '${TRAINER_STEP2_COMPILE_OFF}' == 'null' else float('${TRAINER_STEP2_COMPILE_OFF}')

diff_on = abs(t_on - hooks_loss)
diff_off = abs(t_off - hooks_loss) if t_off is not None else None
gain = base_loss - hooks_loss
penalty = merged_loss - hooks_loss
penalty_ratio = (penalty / gain) if gain > 1e-6 else None

# Strict reviewer decision tree:
# 1) Trainer vs hooks must reconcile within 0.01 (either compile=ON, or compile=OFF confirming compile delta).
#    If trainer(step_2) is higher/unrelated to hooks (diff > 0.01 even with compile=OFF), STOP!
# 2) Relative merge penalty gate (merged - adapter) <= 10% of (base - adapter) must pass.
# 3) All 48 native FP32 Qwen3.5 non-LoRA tensors must be preserved.
if diff_on <= 0.01:
    trainer_status = 'PASS_compile_on_within_0.01'
    trainer_ok = True
elif diff_off is not None and diff_off <= 0.01:
    trainer_status = 'PASS_compile_off_within_0.01_confirms_compile_delta'
    trainer_ok = True
else:
    trainer_status = 'STOP_trainer_vs_hooks_mismatch_gt_0.01'
    trainer_ok = False

fp32_count = int(ms.get('preserved_fp32_tensors', 0))
merge_gate_ok = bool(g['loss_passed'])
proceed_to_vllm = bool(trainer_ok and merge_gate_ok and fp32_count >= 48)

summary = {
    'runtime_env': env,
    'val_rows_scored': rep['val_rows_scored'],
    'preserved_fp32_tensors': fp32_count,
    'preserved_fp32_keys_sample': ms.get('preserved_fp32_keys_sample', []),
    'bf16_merge_rounding': ms.get('bf16_merge_rounding', {}),
    'losses_all50': {
        'trainer_step1_base': float('${TRAINER_BASE_LOSS}'),
        'hf_base': round(base_loss, 6),
        'trainer_step2_compile_on': round(t_on, 6),
        'trainer_step2_compile_off': round(t_off, 6) if t_off is not None else None,
        'hf_step2_bf16_hooks': round(hooks_loss, 6),
        'hf_step2_merged_bf16': round(merged_loss, 6),
    },
    'deltas': {
        'abs_trainer_on_vs_hooks': round(diff_on, 6),
        'abs_trainer_off_vs_hooks': round(diff_off, 6) if diff_off is not None else None,
        'adapter_gain_base_minus_hooks': round(gain, 6),
        'merge_penalty_merged_minus_hooks': round(penalty, 6),
        'merge_penalty_abs_diff': round(abs(penalty), 6),
        'merge_penalty_ratio': round(penalty_ratio, 6) if penalty_ratio is not None else None,
        'max_merge_penalty_ratio': float(g['max_merge_penalty_ratio']),
    },
    'greedy_informational': {
        'exact_matches': g['greedy_exact_matches'],
        'total': g['greedy_total'],
        'status': g['greedy_status'],
    },
    'gates': {
        'trainer_status': trainer_status,
        'trainer_ok': trainer_ok,
        'relative_merge_gate_ok': merge_gate_ok,
        'fp32_48_ok': fp32_count >= 48,
        'proceed_to_vllm': proceed_to_vllm,
    },
}
Path('${SUMMARY_JSON}').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, indent=2), file=sys.stderr)
print('PROCEED' if proceed_to_vllm else 'STOP')
")"

if [[ "${DECISION}" != "PROCEED" ]]; then
  echo "========================================================================="
  echo "[STOP] Step 3 verification gate did NOT clear! Skipping vLLM smoke eval."
  echo "Review ${SUMMARY_JSON} and ${MERGED_DIR}/merge_parity_report.json."
  echo "========================================================================="
  exit 1
fi

echo "=== Step 3 CLEARED! Proceeding to [4/4] vLLM==${VLLM_VERSION} 5x4 val smoke ==="
else
  echo "=== SKIP_PARITY=1: verifying existing ${SUMMARY_JSON} cleared Step 3 ==="
  "${REPO_DIR}/.venv/bin/python" -c "
import json, sys
from pathlib import Path
s = json.loads(Path('${SUMMARY_JSON}').read_text(encoding='utf-8'))
if not (s.get('gates') or {}).get('proceed_to_vllm'):
    print('ERROR: existing summary JSON did not clear Step 3!', file=sys.stderr)
    sys.exit(1)
print('Verified existing Step 3 gate PASSED:', s['gates'])
"
fi

# ---------------------------------------------------------------------------
# [4/4] Serve merged step_2 via vLLM==0.35.0 and run 5 val seeds x 4 rollouts
# ---------------------------------------------------------------------------
if [[ ! -x "${VLLM_VENV}/bin/vllm" ]]; then
  uv venv --python 3.12 "${VLLM_VENV}"
  uv pip install --python "${VLLM_VENV}/bin/python" "vllm==${VLLM_VERSION}"
else
  INSTALLED_VLLM="$("${VLLM_VENV}/bin/python" -c 'import vllm; print(vllm.__version__)')"
  if [[ "${INSTALLED_VLLM}" != "${VLLM_VERSION}" ]]; then
    uv pip install --python "${VLLM_VENV}/bin/python" --force-reinstall "vllm==${VLLM_VERSION}"
  fi
fi
rm -rf "${UV_CACHE_DIR}"

# Ensure merged dir has all required multimodal processor/config assets (e.g. preprocessor_config.json)
# and assert exact chat_template SHA-256 + generation_config.json parity with base BEFORE launching vLLM.
CHAT_TPL_SHA="$(PYTHONPATH="${REPO_DIR}/scripts" "${VLLM_VENV}/bin/python" -c "
import hashlib, json, sys
from pathlib import Path
from transformers import AutoTokenizer
import merge_and_verify_lora as mvl

merged_dir = Path('${MERGED_DIR}')
copied = mvl.sync_missing_base_assets('Qwen/Qwen3.5-9B', merged_dir)
print('Synced missing base-model assets into ${MERGED_DIR}:', copied, file=sys.stderr)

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
")"

echo "Launching vLLM==${VLLM_VERSION} for ${MERGED_DIR}..."
"${VLLM_VENV}/bin/vllm" serve "${MERGED_DIR}" \
  --host 127.0.0.1 \
  --port "${VLLM_PORT}" \
  --max-model-len 49152 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  > "${VLLM_LOG}" 2>&1 &
VLLM_PID=$!

READY=0
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
    echo "vLLM READY after $((i * 5))s!"
    READY=1
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited unexpectedly! Last 40 log lines:" >&2
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  if (( i % 6 == 0 )); then
    echo "  ...still starting vLLM ($((i * 5))s elapsed)"
  fi
  sleep 5
done
if [[ "${READY}" != "1" ]]; then
  echo "ERROR: vLLM timed out after 900s!" >&2
  tail -n 40 "${VLLM_LOG}" >&2 || true
  exit 1
fi

VLLM_FLAGS_JSON="$(printf '["--host","127.0.0.1","--port","%s","--max-model-len","49152","--enable-auto-tool-choice","--tool-call-parser","qwen3_coder","--reasoning-parser","qwen3"]' "${VLLM_PORT}")"

(
  cd "${REPO_DIR}"
  uv run python scripts/eval_stage3_checkpoint.py eval \
    --provider openai \
    --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
    --model "${MERGED_DIR}" \
    --checkpoint-label "sft_smoke_step2" \
    --split val \
    --difficulty messy_compound \
    --count 5 \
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
    --out-dir "${OUT_DIR}"
)

"${REPO_DIR}/.venv/bin/python" -c "
import gzip, json, sys
from pathlib import Path
cands = sorted(Path('${OUT_DIR}').glob('*.json*'))
cands = [p for p in cands if '.checkpoint.jsonl' not in p.name and (p.name.endswith('.json') or p.name.endswith('.json.gz'))]
assert cands, f'No output JSON found in ${OUT_DIR}'
p = cands[-1]
data = json.loads(gzip.open(p, 'rt', encoding='utf-8').read() if p.suffix == '.gz' else p.read_text(encoding='utf-8'))
recorded_sha = (data.get('server_metadata') or {}).get('chat_template_sha256')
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
    f'vLLM 5x4 smoke telemetry ({p.name}): '
    f'rollouts={len(sc)}/20, submissions={submissions}/{len(sc)}, '
    f'turns={turns_total}, non_empty_reasoning={turns_with_reasoning}/{turns_total} ({reasoning_rate * 100:.1f}%), '
    f'total_tool_calls={total_tool_calls}, text_only_turns={total_text_only_turns}, '
    f'invalid_tool_calls={total_invalid_tool_calls}, '
    f'chat_template_sha256={recorded_sha}'
)
if recorded_sha != '${EXPECTED_CHAT_TEMPLATE_SHA256}':
    print(
        f'ERROR: output JSON chat_template_sha256={recorded_sha!r} != expected=${EXPECTED_CHAT_TEMPLATE_SHA256}!',
        file=sys.stderr,
    )
    sys.exit(1)
if len(sc) != 20 or turns_total == 0 or reasoning_rate < 0.90 or total_tool_calls == 0:
    print(
        f'ERROR: vLLM smoke gate failed (rollouts={len(sc)}/20, reasoning_rate={reasoning_rate * 100:.1f}% < 90% or tool_calls={total_tool_calls})!',
        file=sys.stderr,
    )
    sys.exit(1)
print('=== STEP-2 PARITY + vLLM 5x4 SMOKE COMPLETE & PASSED ===')
"
