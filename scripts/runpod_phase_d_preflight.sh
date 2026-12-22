#!/usr/bin/env bash
# CosmReg-Gym Stage 3 (Part 1 Pre-Flight, $2 Cap) — Real step_160 LoRA Parity + 30 Fresh Train Seeds
#
# Runs BOTH approved Part 1 checks in a single auto-stopping 1x H100 session:
#   [1/2] Real `step_160` DCP LoRA adapter on base `Qwen/Qwen3.5-9B`:
#         `prime-rl@ae84c92` trainer (`compile=None`) vs. `vLLM==0.35.0` (`enable_lora=True`)
#         vs. `vLLM==0.35.0` serving merged `/workspace/merged/sft_step160_bf16` on assistant tokens
#         of held-out SFT validation rows (covering DeltaNet-only `in_proj_qkv/z/a/b + out_proj`
#         and all-12 modules; reporting trainer/vLLM shift vs. base, mean/p99/max |Δlogp|, KL(vLLM||trainer)).
#   [2/2] ALWAYS runs regardless of [1/2] parity result:
#         Strict SFT-vs-RL seed disjointness assertion + `sft_step160_bf16` (`k=4`, `messy_compound`)
#         on 30 fresh disjoint `train` seeds (`3000..3029`), reporting pass/4 histogram and non-flat group rate.
#
# Usage (1x H100 80GB, /workspace Object Store mounted, $2 cap / 40 min watchdog):
#   nohup bash -c 'curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/stage3-phase34/scripts/runpod_phase_d_preflight.sh | bash' > /workspace/phase_d_preflight.log 2>&1 &
#   tail -f /workspace/phase_d_preflight.log

set -euo pipefail

PRIME_RL_REPO="${PRIME_RL_REPO:-https://github.com/PrimeIntellect-ai/prime-rl.git}"
PRIME_RL_COMMIT="${PRIME_RL_COMMIT:-ae84c92}"
COSMREG_REPO="${COSMREG_REPO:-https://github.com/snktd/cosmreg-gym.git}"
REPO_BRANCH="${REPO_BRANCH:-stage3-phase34}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.5-9B}"
EXPECTED_CHAT_TEMPLATE_SHA256="${EXPECTED_CHAT_TEMPLATE_SHA256:-a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715}"

REPO_DIR="${REPO_DIR:-/root/cosmreg-gym}"
PRIME_RL_DIR="${PRIME_RL_DIR:-/root/prime-rl}"
VLLM_VENV="${VLLM_VENV:-/root/vllm-env}"
HF_HOME="${HF_HOME_OVERRIDE:-/root/hf_cache}"

MODEL_DIR="${MODEL_DIR:-/workspace/merged/sft_step160_bf16}"
CKPT_STEP160_DIR="${CKPT_STEP160_DIR:-}"
PARITY_WORK_DIR="${PARITY_WORK_DIR:-/tmp/phase_d_lora_parity}"
PARITY_OUT_JSON="${PARITY_OUT_JSON:-/workspace/runs/stage3/phase_d_lora_logprob_parity.json}"
FRESH30_OUT_DIR="${FRESH30_OUT_DIR:-/workspace/results/stage3/sft_step160_train30_fresh_k4}"
FRESH30_SUMMARY_JSON="${FRESH30_SUMMARY_JSON:-/workspace/runs/stage3/phase_d_train30_fresh_summary.json}"

VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_LOG="${VLLM_LOG:-/tmp/vllm_phase_d_preflight.log}"
CONCURRENCY="${CONCURRENCY:-12}"
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-2400}"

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
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  echo "=== Final /workspace disk usage ==="
  df -h /workspace || true
  if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID}..."
    runpodctl stop pod "${RUNPOD_POD_ID}" || true
    echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (GPU compute billing paused), NOT terminated."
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
    trap '' TERM INT HUP
    WD_PID="${BASHPID}"
    echo "WATCHDOG: Session exceeded ${MAX_RUNTIME_SECONDS}s cap; killing process group and stopping pod..." >&2
    _kill_descendants() {
      local sig="$1" parent="$2" child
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
      runpodctl stop pod "${RUNPOD_POD_ID}" || true
    fi
    kill -KILL "${MAIN_PID}" 2>/dev/null || true
    if [[ -n "${MAIN_PGID}" && "${MAIN_PGID}" =~ ^[0-9]+$ && "${MAIN_PGID}" -gt 1 ]]; then
      kill -KILL -"${MAIN_PGID}" 2>/dev/null || true
    fi
  ) &
  WATCHDOG_PID=$!
fi

echo "=== Phase D Pre-Flight: Real step_160 LoRA Parity + 30 Fresh Train Seeds ==="
PREFLIGHT_FAIL=0
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: nvidia-smi not found." >&2
  PREFLIGHT_FAIL=1
else
  GPU_INFO="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -n 1 || true)"
  echo "  GPU: ${GPU_INFO}"
  DRIVER_MAJOR="$(echo "${GPU_INFO}" | awk -F',' '{print $2}' | tr -d ' ' | cut -d'.' -f1)"
  if [[ -z "${DRIVER_MAJOR}" || "${DRIVER_MAJOR}" -lt 580 ]]; then
    echo "PREFLIGHT FAIL: NVIDIA driver '${DRIVER_MAJOR:-unknown}' < 580 (required for torch 2.14.0+cu130)." >&2
    PREFLIGHT_FAIL=1
  fi
fi
if ! command -v nvcc >/dev/null 2>&1 || ! command -v gcc >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: nvcc/gcc/g++ required to build mamba-ssm. Use PyTorch CUDA 13.2 template." >&2
  PREFLIGHT_FAIL=1
fi
ROOT_FREE_GB="$(df -BG --output=avail /root | tail -n 1 | tr -dc '0-9')"
echo "  Disk free: /root=${ROOT_FREE_GB:-0} GiB (min 45 GiB)"
if [[ -z "${ROOT_FREE_GB}" || "${ROOT_FREE_GB}" -lt 45 ]]; then
  echo "PREFLIGHT FAIL: /root has ${ROOT_FREE_GB:-0} GiB free (< 45 GiB; set Container Disk >= 80 GB)." >&2
  PREFLIGHT_FAIL=1
fi
if [[ ! -f "${MODEL_DIR}/model.safetensors.index.json" ]]; then
  echo "PREFLIGHT FAIL: Missing ${MODEL_DIR}/model.safetensors.index.json!" >&2
  PREFLIGHT_FAIL=1
fi

# Auto-discover Phase C full run's checkpoints/step_160 if not passed explicitly
if [[ -z "${CKPT_STEP160_DIR}" ]]; then
  if [[ -f "/workspace/runs/stage3/cosmreg-v024-sft-qwen35-9b-lora/checkpoints/step_160/trainer/mapping.json" ]]; then
    CKPT_STEP160_DIR="/workspace/runs/stage3/cosmreg-v024-sft-qwen35-9b-lora/checkpoints/step_160"
  else
    for _cand in $(ls -dt /workspace/runs/stage3/*/checkpoints/step_160 2>/dev/null || true); do
      if [[ -f "${_cand}/trainer/mapping.json" ]]; then
        CKPT_STEP160_DIR="${_cand}"
        break
      fi
    done
  fi
fi
if [[ -z "${CKPT_STEP160_DIR}" || ! -f "${CKPT_STEP160_DIR}/trainer/mapping.json" ]]; then
  echo "PREFLIGHT FAIL: Could not locate step_160 DCP checkpoint with trainer/mapping.json (CKPT_STEP160_DIR='${CKPT_STEP160_DIR}')!" >&2
  echo "Contents of /workspace/runs/stage3/:" >&2
  ls -la /workspace/runs/stage3/ >&2 || true
  PREFLIGHT_FAIL=1
fi
if [[ "${PREFLIGHT_FAIL}" != "0" ]]; then
  echo "ERROR: Preflight failed before installing any packages. Aborting cleanly." >&2
  exit 1
fi
echo "Preflight PASSED."
echo "Using merged model:   ${MODEL_DIR}"
echo "Using step_160 DCP:   ${CKPT_STEP160_DIR}"
df -h /root /workspace || true

mkdir -p "${HF_HOME}" "${PARITY_WORK_DIR}" "$(dirname "${PARITY_OUT_JSON}")" "${FRESH30_OUT_DIR}"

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
(cd "${REPO_DIR}" && uv sync)
rm -rf "${UV_CACHE_DIR}"

# Export v1 held-out validation.jsonl (exact same val50 used in Phase C) for assistant-token parity
echo "Exporting v1 held-out validation.jsonl (verified SHA-256) for assistant-token parity..."
(
  cd "${REPO_DIR}"
  uv run python scripts/export_stage3_sft_qwen35.py \
    --dataset-version v1 \
    --out-dir data_rl/stage3/sft_qwen35_reasoning \
    --verify-expected-sha256
)

# Install pinned prime-rl@ae84c92 (for trainer forward) and vllm==0.35.0 (for LoRA + merged inference)
if [[ ! -d "${PRIME_RL_DIR}/.git" ]]; then
  git clone "${PRIME_RL_REPO}" "${PRIME_RL_DIR}"
fi
git -C "${PRIME_RL_DIR}" fetch --all --tags
git -C "${PRIME_RL_DIR}" checkout "${PRIME_RL_COMMIT}"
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

if [[ ! -x "${VLLM_VENV}/bin/vllm" ]]; then
  uv venv --python 3.12 "${VLLM_VENV}"
  uv pip install --python "${VLLM_VENV}/bin/python" "vllm==${VLLM_VERSION}"
fi
rm -rf "${UV_CACHE_DIR}"

# [1/2] Real step_160 trainer vs. vLLM LoRA vs. vLLM merged parity (3 separate GPU processes!)
# NEVER abort [2/2] if parity fails — capture status and always proceed to the 30-seed train eval.
echo "[1/2] Running real step_160 trainer vs. vLLM LoRA vs. vLLM merged parity on assistant tokens..."
PARITY_RC=0
set +e
PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" \
  "${PRIME_RL_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/verify_phase_d_preflight.py" trainer-export \
  --base-model "${BASE_MODEL}" \
  --ckpt-dir "${CKPT_STEP160_DIR}" \
  --val-jsonl "${REPO_DIR}/data_rl/stage3/sft_qwen35_reasoning/validation.jsonl" \
  --work-dir "${PARITY_WORK_DIR}" \
  --num-val-rows 4 \
  --max-tokens 32768
STEP1A_RC=$?
if [[ "${STEP1A_RC}" == "0" ]]; then
  PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" \
    "${VLLM_VENV}/bin/python" "${REPO_DIR}/scripts/verify_phase_d_preflight.py" vllm-score-lora \
    --base-model "${BASE_MODEL}" \
    --work-dir "${PARITY_WORK_DIR}" \
    --max-model-len 32768
  STEP1B_RC=$?
  echo "  vllm-score-lora exit code: ${STEP1B_RC}"
  PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" \
    "${VLLM_VENV}/bin/python" "${REPO_DIR}/scripts/verify_phase_d_preflight.py" vllm-score-merged \
    --merged-model-dir "${MODEL_DIR}" \
    --work-dir "${PARITY_WORK_DIR}" \
    --out-json "${PARITY_OUT_JSON}" \
    --max-model-len 32768
  STEP1C_RC=$?
  if [[ "${STEP1B_RC}" != "0" ]]; then
    PARITY_RC="${STEP1B_RC}"
  else
    PARITY_RC="${STEP1C_RC}"
  fi
else
  PARITY_RC="${STEP1A_RC}"
fi
set -e
echo "[1/2] Parity step finished with exit code ${PARITY_RC} (proceeding unconditionally to [2/2] 30-seed disjoint train eval)..."

# [2/2] 30 fresh disjoint RL-train seeds (3000..3029 x 4 rollouts = 120)
echo "[2/2] Verifying strict SFT-vs-RL seed disjointness and evaluating sft_step160_bf16 on train seeds 3000..3029 (k=4)..."
(
  cd "${REPO_DIR}"
  PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" uv run python -c "
import json
from pathlib import Path
import verify_phase_d_preflight as pf
m = json.loads(Path('data_rl/stage3/sft_qwen35_reasoning/manifest.json').read_text())
sft_tr = range(m['train']['seed_min'], m['train']['seed_max'] + 1)
sft_va = range(m['validation']['seed_min'], m['validation']['seed_max'] + 1)
res = pf.assert_sft_rl_seed_disjointness(sft_train_seeds=sft_tr, sft_val_seeds=sft_va, rl_train_seeds=range(3000, 3030))
print('Verified SFT-vs-RL seed disjointness:', json.dumps(res))
"
)

CHAT_TPL_SHA="$(PYTHONPATH="${REPO_DIR}/scripts" "${VLLM_VENV}/bin/python" -c "
import hashlib, json, sys
from pathlib import Path
from transformers import AutoTokenizer
import merge_and_verify_lora as mvl

merged_dir = Path('${MODEL_DIR}')
tok = AutoTokenizer.from_pretrained(str(merged_dir))
actual_sha = hashlib.sha256((tok.chat_template or '').encode('utf-8')).hexdigest()
base_gen_path = mvl.resolve_base_generation_config_path('${BASE_MODEL}')
parity = mvl.verify_serving_parity_assets(
    merged_dir=merged_dir,
    base_generation_config_path=base_gen_path,
    actual_chat_template_sha=actual_sha,
    expected_chat_template_sha='${EXPECTED_CHAT_TEMPLATE_SHA256}',
)
print('Verified serving parity assets:', json.dumps(parity), file=sys.stderr)
print(actual_sha)
")"

"${VLLM_VENV}/bin/vllm" serve "${MODEL_DIR}" \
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
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  sleep 5
done
if [[ "${READY}" != "1" ]]; then
  echo "ERROR: vLLM timed out after 900s!" >&2
  exit 1
fi

VLLM_FLAGS_JSON="$(printf '["--host","127.0.0.1","--port","%s","--max-model-len","49152","--enable-auto-tool-choice","--tool-call-parser","qwen3_coder","--reasoning-parser","qwen3"]' "${VLLM_PORT}")"
(
  cd "${REPO_DIR}"
  uv run python scripts/eval_stage3_checkpoint.py eval \
    --provider openai \
    --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
    --model "${MODEL_DIR}" \
    --checkpoint-label "sft_step160_train30_fresh" \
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
    --out-dir "${FRESH30_OUT_DIR}"
)

PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" "${REPO_DIR}/.venv/bin/python" -c "
import gzip, json
from pathlib import Path
import verify_phase_d_preflight as pf

cands = sorted(Path('${FRESH30_OUT_DIR}').glob('*.json*'))
cands = [p for p in cands if '.checkpoint.jsonl' not in p.name and (p.name.endswith('.json') or p.name.endswith('.json.gz'))]
p = cands[-1]
d = json.loads(gzip.open(p, 'rt').read() if p.suffix == '.gz' else p.read_text())
gv = pf.summarize_group_variance(d['scenarios'])
hm = d.get('metrics', {}).get('stage3_honest_metrics') or {}
summary = {
    'results_file': str(p),
    'parity_exit_code': int('${PARITY_RC}'),
    'group_variance': gv,
    'seed_type_breakdown': hm.get('seed_type_breakdown'),
    'submission_rate': hm.get('submission_rate'),
    'per_rule_metrics': hm.get('per_rule_metrics'),
}
Path('${FRESH30_SUMMARY_JSON}').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
print('=== 30 FRESH RL-TRAIN SEEDS (3000..3029) SUMMARY ===')
print(json.dumps(summary, indent=2))
"
echo "=== PHASE D PRE-FLIGHT COMPLETE (parity_rc=${PARITY_RC}) ==="
