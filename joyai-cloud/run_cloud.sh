#!/bin/bash
# Launch JoyAI-Video-Edit on a cloud GPU with the official per-card settings.
# Works on RunPod, Vast.ai and AWS EC2 (e.g. g7e.2xlarge with Deep Learning AMI).
#
#   bash run_cloud.sh 480      # 840x480 @ 24 fps (RTX PRO 6000 or RTX 5090)
#   bash run_cloud.sh 720      # 1248x720 @ 16 fps (RTX PRO 6000 only)
#
# First run: if setup has not finished yet, runs setup_cloud.sh (same folder) automatically.
# Then prints how to open the UI in Chrome and starts the server.
set -euo pipefail
ulimit -s unlimited 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RES="${1:-480}"
PORT="${JOYOMNI_PORT:-8080}"

case "$RES" in 480|720) ;; *) echo "usage: run_cloud.sh 480|720"; exit 1 ;; esac

# ---------------------------------------------------------------- workspace
# Same rule as setup_cloud.sh: $WS if set, else /workspace (created with sudo if needed,
# e.g. on EC2 where you log in as 'ubuntu'), else ~/workspace.
resolve_ws() {
  if [ -z "${WS:-}" ]; then
    if [ -d /workspace ] && [ -w /workspace ]; then
      WS=/workspace
    else
      local S=""; [ "$(id -u)" -ne 0 ] && S="sudo"
      if [ -z "$S" ] || sudo -n true 2>/dev/null; then
        $S mkdir -p /workspace && $S chown "$(id -u):$(id -g)" /workspace && WS=/workspace
      fi
    fi
  fi
  WS="${WS:-$HOME/workspace}"
  mkdir -p "$WS"
}
resolve_ws
export WS

REPO_DIR="$WS/JoyAI-Video-Edit"
CONDA_SH="$WS/miniforge3/etc/profile.d/conda.sh"
CK="$REPO_DIR/deploy/deps/checkpoints"
SETUP_MARK="$REPO_DIR/deploy/.setup_done"

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: no NVIDIA driver. On AWS use a GPU instance (g7e) with the Deep Learning AMI."; exit 1; }

# ---------------------------------------------------------------- auto setup
if [ ! -f "$SETUP_MARK" ]; then
  [ -f "$SCRIPT_DIR/setup_cloud.sh" ] || { echo "Setup not done and setup_cloud.sh not found next to run_cloud.sh."; exit 1; }
  echo "==== Setup not finished yet -> running setup_cloud.sh first (WS=$WS)"
  bash "$SCRIPT_DIR/setup_cloud.sh"
  [ -f "$SETUP_MARK" ] || { echo "Setup did not finish; fix the error above and re-run."; exit 1; }
fi

# ---------------------------------------------------------------- per-card settings
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -dc 0-9)

# Defaults = RTX PRO 6000 official config (cuDNN SDPA, no FA4, no SageAttention).
EXTRA_ENV=(JOYOMNI_FA4_ATTN=0 JOYOMNI_SAGE_ATTN=0)
PE_BACKEND=none
[ -d "$CK/Qwen3.6-27B-GPTQ-Int4-FOEM" ] && PE_BACKEND=qwen

if [ "$GPU_MEM" -lt 60000 ]; then
  # 32 GB class (RTX 5090): official low-VRAM config, PE off, 480p only.
  EXTRA_ENV+=(JOYOMNI_LOW_VRAM=1 JOYOMNI_FP8_FAST_ACCUM=1)
  PE_BACKEND=none
  # If SageAttention is not installed, the server logs it and falls back to SDPA.
  [[ "$GPU_NAME" == *5090* ]] && EXTRA_ENV+=(JOYOMNI_SAGE_ATTN=1)
  if [ "$RES" = 720 ]; then echo "720p needs a 96 GB card; using 480p."; RES=480; fi
fi

# End-stage downlink upscale: JoyAI inference stays at 480/720; wall can be 1080p via AI SR.
EXTRA_ENV+=(
  JOYOMNI_END_UPSCALE_MODE="${JOYOMNI_END_UPSCALE_MODE:-ai}"
  JOYOMNI_END_UPSCALE_WIDTH="${JOYOMNI_END_UPSCALE_WIDTH:-1920}"
  JOYOMNI_END_UPSCALE_HEIGHT="${JOYOMNI_END_UPSCALE_HEIGHT:-1080}"
  JOYOMNI_END_UPSCALE_TILE="${JOYOMNI_END_UPSCALE_TILE:-512}"
  JOYOMNI_END_UPSCALE_PRELOAD="${JOYOMNI_END_UPSCALE_PRELOAD:-1}"
)

case "$RES" in
  480) W=840;  H=480; FPS=24 ;;
  720) W=1248; H=720; FPS=16 ;;
esac

# Port already taken (e.g. an old server still running)?
if command -v ss >/dev/null && ss -ltn "sport = :$PORT" | grep LISTEN >/dev/null; then
  echo "Port $PORT is already in use (old server still running?). Stop it, or use JOYOMNI_PORT=xxxx."
  exit 1
fi

SLUG=$(echo "$GPU_NAME" | tr -cs 'A-Za-z0-9' '_' | tr 'A-Z' 'a-z')
LOG="$REPO_DIR/deploy/logs_cloud/run_${RES}p_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$(dirname "$LOG")"

# ---------------------------------------------------------------- how to connect
aws_public_ip() {
  local t ip
  t=$(curl -sf -m 1 -X PUT http://169.254.169.254/latest/api/token \
        -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null) || return 0
  [ -n "$t" ] || return 0
  ip=$(curl -sf -m 1 -H "X-aws-ec2-metadata-token: $t" \
        http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null) || ip=""
  if [[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then echo "$ip"; else echo "none"; fi
}

echo "GPU: $GPU_NAME (${GPU_MEM} MiB) | inference ${W}x${H} @ ${FPS} | PE: $PE_BACKEND"
echo "End-upscale: mode=${JOYOMNI_END_UPSCALE_MODE:-ai} output=${JOYOMNI_END_UPSCALE_WIDTH:-1920}x${JOYOMNI_END_UPSCALE_HEIGHT:-1080} tile=${JOYOMNI_END_UPSCALE_TILE:-512}"
echo "Workspace: $WS"
echo "Log: $LOG"
echo
echo "=================================================================="
echo " When you see 'Uvicorn running' (model loading takes a few minutes):"
if [ -n "${RUNPOD_POD_ID:-}" ]; then
  echo "   https://${RUNPOD_POD_ID}-${PORT}.proxy.runpod.net/"
  echo "   (port $PORT must be listed under the pod's HTTP ports)"
else
  AWS_IP=$(aws_public_ip)
  if [ -n "$AWS_IP" ]; then
    echo " AWS EC2 detected."
    if [ "$AWS_IP" != none ]; then
      echo " Recommended (no port to open): on YOUR computer run"
      echo "   ssh -i <your-key>.pem -L ${PORT}:localhost:${PORT} $(whoami)@${AWS_IP}"
      echo " then open  http://localhost:${PORT}/"
      echo
      echo " Or directly: http://${AWS_IP}:${PORT}/"
      echo "   (needs a Security Group inbound rule TCP ${PORT}, source = My IP only)"
    else
      echo " Instance has no public IP: connect via a bastion / SSM port forwarding to port ${PORT}."
    fi
  else
    echo " On your computer: ssh -L ${PORT}:localhost:${PORT} <user>@<this machine>"
    echo " then open  http://localhost:${PORT}/"
  fi
fi
echo "=================================================================="
if [ -z "${TMUX:-}" ] && command -v tmux >/dev/null; then
  echo "Tip: not inside tmux; the server stops if this SSH session drops. (tmux new -s joy)"
fi
echo

cd "$REPO_DIR"
env "${EXTRA_ENV[@]}" \
  JOYOMNI_CONDA_SH="$CONDA_SH" \
  JOYOMNI_CONDA_ENV=joyai-video-edit \
  JOYOMNI_CACHE_ROOT="$REPO_DIR/deploy/deps/cache_$SLUG" \
  JOYOMNI_PE_BACKEND="$PE_BACKEND" \
  JOYOMNI_WIDTH=$W JOYOMNI_HEIGHT=$H JOYOMNI_FPS=$FPS \
  JOYOMNI_HOST=0.0.0.0 JOYOMNI_PORT="$PORT" \
  bash deploy/run_server.sh --profile-timings 2>&1 | tee "$LOG"
