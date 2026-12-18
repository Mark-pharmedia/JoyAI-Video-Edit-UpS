#!/bin/bash
set -euo pipefail
ulimit -s unlimited 2>/dev/null || true

export WS="${WS:-/data}"
mkdir -p "$WS"

REPO_DIR="$WS/JoyAI-Video-Edit"
JOYAI_REPO="${JOYAI_REPO:-https://github.com/Mark-pharmedia/JoyAI-Video-Edit-UpS.git}"

if [ ! -f "$REPO_DIR/deploy/run_server.sh" ]; then
  echo "==== Cloning fork -> $REPO_DIR"
  git clone --depth 1 "$JOYAI_REPO" "$REPO_DIR"
fi

cd "$REPO_DIR"

if [ ! -f deploy/.setup_done ]; then
  echo "==== First boot: joyai-cloud setup (long; checkpoints + joyomni_ops)"
  export PE="${PE:-0}"
  bash joyai-cloud/setup_cloud.sh
fi

export JOYOMNI_PORT="${JOYOMNI_PORT:-7860}"
export JOYOMNI_HOST="${JOYOMNI_HOST:-0.0.0.0}"
export JOYOMNI_END_UPSCALE_MODE="${JOYOMNI_END_UPSCALE_MODE:-ai}"
export JOYOMNI_END_UPSCALE_WIDTH="${JOYOMNI_END_UPSCALE_WIDTH:-1920}"
export JOYOMNI_END_UPSCALE_HEIGHT="${JOYOMNI_END_UPSCALE_HEIGHT:-1080}"
export JOYOMNI_END_UPSCALE_TILE="${JOYOMNI_END_UPSCALE_TILE:-512}"
export JOYOMNI_END_UPSCALE_PRELOAD="${JOYOMNI_END_UPSCALE_PRELOAD:-1}"

RES="${JOYOMNI_RES:-480}"
echo "==== Starting JoyAI + upscale (${RES}p) on :${JOYOMNI_PORT}"
exec bash joyai-cloud/run_cloud.sh "$RES"