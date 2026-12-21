#!/usr/bin/env bash
# CosmReg-Gym Stage 3 (Phase C) — Pinned RunPod LoRA SFT + Merge Parity + vLLM Eval Runner
#
# Installs `prime-rl` pinned to exact commit `ae84c92` in an isolated venv (`/root/prime-rl`),
# keeps `cosmreg-gym` (`/root/cosmreg-gym`) and `vllm==0.35.0` (`/root/vllm-env`) cleanly isolated,
# regenerates the Qwen3.5 SFT dataset with `--verify-expected-sha256`, runs LoRA SFT, verifies
# standalone HF BF16 merge parity against BOTH unmerged hooks AND trainer-logged validation losses,
# evaluates via vLLM `0.35.0`, and auto-stops the pod on exit (`AUTO_STOP_POD=1`).
#
# Usage on a fresh RunPod 1x H100 80GB pod (with Object Store mounted at /workspace):
#   # 2-step end-to-end smoke gate (~15-25 min, cap $3):
#   curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/stage3-phase34/scripts/runpod_phase_c_sft.sh | \
#     MODE=smoke bash
#
#   # Full 160-step LoRA SFT + step_80 & step_160 merge parity + full val k=4 evals:
#   curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/stage3-phase34/scripts/runpod_phase_c_sft.sh | \
#     MODE=full bash
#
# Also supports direct CLI invocation:
#   bash scripts/runpod_phase_c_sft.sh --mode smoke
#   bash scripts/runpod_phase_c_sft.sh --mode full

set -euo pipefail

MODE="${MODE:-smoke}"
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
    *)
      echo "ERROR: Unknown argument: $1 (expected --mode smoke|full)" >&2
      exit 2
      ;;
  esac
done

if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "ERROR: Invalid MODE='${MODE}' (expected 'smoke' or 'full')." >&2
  exit 2
fi

# Exact pinned versions (matching Phase B & external audit requirements)
PRIME_RL_REPO="${PRIME_RL_REPO:-https://github.com/PrimeIntellect-ai/prime-rl.git}"
PRIME_RL_COMMIT="${PRIME_RL_COMMIT:-ae84c92}"
COSMREG_REPO="${COSMREG_REPO:-https://github.com/snktd/cosmreg-gym.git}"
REPO_BRANCH="${REPO_BRANCH:-stage3-phase34}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"

# Isolated directories on fast local container disk (/root); persistent outputs go under /workspace
REPO_DIR="${REPO_DIR:-/root/cosmreg-gym}"
PRIME_RL_DIR="${PRIME_RL_DIR:-/root/prime-rl}"
VLLM_VENV="${VLLM_VENV:-/root/vllm-env}"
HF_HOME="${HF_HOME_OVERRIDE:-/root/hf_cache}"
RUN_ROOT="${RUN_ROOT:-/workspace/runs/stage3}"
MERGED_ROOT="${MERGED_ROOT:-/workspace/merged}"
RESULTS_ROOT="${RESULTS_ROOT:-/workspace/results/stage3}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_LOG="${VLLM_LOG:-/tmp/vllm_phase_c.log}"
CONCURRENCY="${CONCURRENCY:-12}"
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
TRAINER_LOSS_TOL="${TRAINER_LOSS_TOL:-0.01}"
LOSS_TOL="${LOSS_TOL:-0.005}"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="/root/.cache/uv"
export UV_LINK_MODE="copy"
export HF_HOME

VLLM_PID=""
VRAM_MON_PID=""
VRAM_LOG="/tmp/phase_c_vram_peak.log"

cleanup() {
  local exit_code=$?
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
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID} to prevent idle billing..."
    if command -v runpodctl >/dev/null 2>&1; then
      runpodctl stop pod "${RUNPOD_POD_ID}" || true
    else
      echo "WARNING: runpodctl not found; please stop/terminate pod ${RUNPOD_POD_ID} manually!" >&2
    fi
  fi
  exit "${exit_code}"
}
trap cleanup EXIT

echo "=== CosmReg-Gym Stage 3 Phase C Runner (mode=${MODE}) ==="
echo "cosmreg-gym branch=${REPO_BRANCH} | prime-rl commit=${PRIME_RL_COMMIT} | vLLM==${VLLM_VERSION}"
echo "HF_HOME=${HF_HOME} | RUN_ROOT=${RUN_ROOT} | MERGED_ROOT=${MERGED_ROOT} | AUTO_STOP_POD=${AUTO_STOP_POD}"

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

# ---------------------------------------------------------------------------
# [2/7] Regenerate Qwen3.5 SFT + held-out val50 dataset with SHA-256 gate
# ---------------------------------------------------------------------------
echo "[2/7] Exporting & SHA-256 verifying Qwen3.5 SFT dataset..."
(
  cd "${REPO_DIR}"
  uv run python scripts/export_stage3_sft_qwen35.py \
    --out-dir data_rl/stage3/sft_qwen35_reasoning \
    --verify-expected-sha256
)

# ---------------------------------------------------------------------------
# [3/7] Install prime-rl pinned to exact commit ae84c92 in isolated venv
# ---------------------------------------------------------------------------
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

# Sanity-verify isolated prime-rl venv imports (torch, transformers, safetensors, datasets, renderers)
"${PRIME_RL_DIR}/.venv/bin/python" -c "import torch, transformers, safetensors, datasets, renderers, prime_rl; print('prime-rl venv OK:', torch.__version__, transformers.__version__)"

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

# ---------------------------------------------------------------------------
# [5/7] Run LoRA SFT (smoke=2 steps | full=160 steps) + monitor peak VRAM
# ---------------------------------------------------------------------------
if [[ "${MODE}" == "smoke" ]]; then
  SFT_TOML="${REPO_DIR}/configs/stage3/sft_warmstart_qwen3_5_9b_runpod_lora_smoke2.toml"
  RUN_NAME="cosmreg-v024-sft-qwen35-9b-lora-smoke2"
  STEPS_TO_VERIFY=(2)
  EVAL_COUNT=5
  EVAL_ROLLOUTS=4
else
  SFT_TOML="${REPO_DIR}/configs/stage3/sft_warmstart_qwen3_5_9b_runpod_lora.toml"
  RUN_NAME="cosmreg-v024-sft-qwen35-9b-lora"
  STEPS_TO_VERIFY=(80 160)
  EVAL_COUNT=120
  EVAL_ROLLOUTS=4
fi

RUN_DIR="${RUN_ROOT}/${RUN_NAME}"
SFT_LOG="${RUN_ROOT}/${RUN_NAME}_sft.log"

echo "[5/7] Launching prime-rl SFT (${SFT_TOML}) -> log: ${SFT_LOG}..."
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

(
  cd "${PRIME_RL_DIR}"
  "${PRIME_RL_DIR}/.venv/bin/sft" @ "${SFT_TOML}" 2>&1 | tee "${SFT_LOG}"
)

if [[ -n "${VRAM_MON_PID}" ]] && kill -0 "${VRAM_MON_PID}" 2>/dev/null; then
  kill "${VRAM_MON_PID}" 2>/dev/null || true
  wait "${VRAM_MON_PID}" 2>/dev/null || true
  VRAM_MON_PID=""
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

# Extract trainer-logged validation losses cleanly (stripping ANSI escapes)
extract_trainer_val_loss() {
  local step_num="$1"
  "${REPO_DIR}/.venv/bin/python" -c "
import re, sys
from pathlib import Path
text = Path('${SFT_LOG}').read_text(encoding='utf-8', errors='replace')
clean = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text)
matches = re.findall(r'Validation\s*\|\s*Step\s+${step_num}\s*\|\s*Loss\s+([0-9]+(?:\.[0-9]+)?)', clean)
if not matches:
    sys.exit(1)
print(matches[-1])
"
}

VAL_LOSS_STEP0="$(extract_trainer_val_loss 0)" || {
  echo "ERROR: Could not parse 'Validation | Step 0 | Loss <X>' from ${SFT_LOG}!" >&2
  exit 1
}
echo "Parsed trainer step-0 validation loss: ${VAL_LOSS_STEP0}"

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
# [6/7 & 7/7] Per-checkpoint: assert mapping.json -> merge + trainer-loss parity -> vLLM eval
# ---------------------------------------------------------------------------
for STEP in "${STEPS_TO_VERIFY[@]}"; do
  CKPT_DIR="${RUN_DIR}/checkpoints/step_${STEP}"
  MAPPING_FILE="${CKPT_DIR}/trainer/mapping.json"
  if [[ ! -f "${MAPPING_FILE}" ]]; then
    echo "ERROR: Expected LoRA mapping file not found at ${MAPPING_FILE}!" >&2
    ls -la "${CKPT_DIR}" "${CKPT_DIR}/trainer" 2>/dev/null || true
    exit 1
  fi
  echo "Verified ${MAPPING_FILE} exists."

  VAL_LOSS_CKPT="$(extract_trainer_val_loss "${STEP}")" || {
    echo "ERROR: Could not parse 'Validation | Step ${STEP} | Loss <X>' from ${SFT_LOG}!" >&2
    exit 1
  }
  echo "Parsed trainer step-${STEP} validation loss: ${VAL_LOSS_CKPT}"

  if [[ "${MODE}" == "smoke" ]]; then
    MERGED_DIR="${MERGED_ROOT}/sft_smoke_step${STEP}_bf16"
    OUT_DIR="${RESULTS_ROOT}/sft_smoke_step${STEP}_val5x4"
    CKPT_LABEL="sft_smoke_step${STEP}"
  else
    MERGED_DIR="${MERGED_ROOT}/sft_step${STEP}_bf16"
    OUT_DIR="${RESULTS_ROOT}/sft_step${STEP}_val_avg4"
    CKPT_LABEL="sft_step${STEP}"
  fi
  mkdir -p "${OUT_DIR}"

  echo "[6/7] Merging & verifying LoRA parity for step_${STEP} -> ${MERGED_DIR}..."
  PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" \
    "${PRIME_RL_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/merge_and_verify_lora.py" \
    --ckpt-dir "${CKPT_DIR}" \
    --base-model Qwen/Qwen3.5-9B \
    --val-jsonl "${REPO_DIR}/data_rl/stage3/sft_qwen35_reasoning/validation.jsonl" \
    --output-dir "${MERGED_DIR}" \
    --loss-tol "${LOSS_TOL}" \
    --trainer-loss-tol "${TRAINER_LOSS_TOL}" \
    --trainer-val-loss-step0 "${VAL_LOSS_STEP0}" \
    --trainer-val-loss-ckpt "${VAL_LOSS_CKPT}" \
    --require-trainer-val-loss

  echo "[7/7] Serving ${MERGED_DIR} via vLLM==${VLLM_VERSION} and evaluating val (${EVAL_COUNT} x ${EVAL_ROLLOUTS})..."
  start_vllm_for_dir "${MERGED_DIR}"

  CHAT_TPL_SHA="$("${PRIME_RL_DIR}/.venv/bin/python" -c "
import hashlib
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('${MERGED_DIR}')
print(hashlib.sha256((t.chat_template or '').encode('utf-8')).hexdigest())
")"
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

  # In smoke mode, assert non-empty reasoning AND parsed tool calls across the 5x4=20 rollouts
  if [[ "${MODE}" == "smoke" ]]; then
    "${REPO_DIR}/.venv/bin/python" -c "
import gzip, json, sys
from pathlib import Path
cands = sorted(Path('${OUT_DIR}').glob('*.json*'))
cands = [p for p in cands if not p.name.endswith('.checkpoint.jsonl')]
assert cands, f'No output JSON found in ${OUT_DIR}'
p = cands[-1]
data = json.loads(gzip.open(p, 'rt', encoding='utf-8').read() if p.suffix == '.gz' else p.read_text(encoding='utf-8'))
sc = data['scenarios']
turns_total = 0
turns_with_reasoning = 0
total_tool_calls = 0
for row in sc:
    total_tool_calls += int((row.get('trajectory_metrics') or {}).get('total_tool_calls', 0))
    for tm in (row.get('turn_metadata') or []):
        turns_total += 1
        if str(tm.get('reasoning') or '').strip():
            turns_with_reasoning += 1
print(f'Smoke telemetry ({p.name}): rollouts={len(sc)}, turns={turns_total}, non_empty_reasoning={turns_with_reasoning}, total_tool_calls={total_tool_calls}')
if len(sc) != ${EVAL_COUNT} * ${EVAL_ROLLOUTS}:
    print('ERROR: unexpected rollout count', file=sys.stderr)
    sys.exit(1)
if turns_with_reasoning == 0 or total_tool_calls == 0:
    print('ERROR: merged vLLM model emitted zero reasoning or zero parsed tool calls!', file=sys.stderr)
    sys.exit(1)
print('SMOKE GATE PASSED: non-empty reasoning and parsed tool calls verified on merged BF16 model!')
"
  fi

  stop_vllm
done

echo "=== Phase C (${MODE}) COMPLETE ==="
echo "SFT log: ${SFT_LOG}"
echo "Merged dirs under: ${MERGED_ROOT}"
echo "Eval results under: ${RESULTS_ROOT}"
