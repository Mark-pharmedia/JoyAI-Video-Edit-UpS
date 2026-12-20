#!/bin/bash
# JoyAI-Video-Edit setup on a rented cloud GPU (RunPod / Vast.ai / AWS EC2).
# Targets the officially validated cards: RTX PRO 6000 (96 GB, e.g. AWS g7e) or RTX 5090 (32 GB).
# Everything is installed under /workspace (the persistent volume), so a stopped pod keeps it.
# On EC2 (user 'ubuntu', no /workspace) it creates /workspace with sudo; falls back to ~/workspace.
# run_cloud.sh calls this automatically on first run.
#
#   bash setup_cloud.sh              # PRO 6000: also installs the local prompt enhancer (Qwen PE)
#   PE=0 bash setup_cloud.sh         # skip the prompt enhancer (saves ~20 GB download)
#
# Idempotent: re-run after any failure; finished steps are skipped.
set -euo pipefail
: "${NVCC_PREPEND_FLAGS:=}" "${NVCC_APPEND_FLAGS:=}"
export NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
ulimit -s unlimited 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Same rule as run_cloud.sh: $WS if set, else /workspace (created with sudo if needed), else ~/workspace.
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

JOYAI_REPO="${JOYAI_REPO:-https://github.com/Mark-pharmedia/JoyAI-Video-Edit-UpS.git}"
REPO_DIR="$WS/JoyAI-Video-Edit"
CONDA_DIR="$WS/miniforge3"
ENV_NAME=joyai-video-edit
LOG_DIR="$REPO_DIR/deploy/logs_cloud"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

step() { echo; echo "==== [$1] $2"; }

# ---------------------------------------------------------------- 0. machine
step 0 "Checking machine"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: no NVIDIA driver. On AWS use a GPU instance (g7e) with the Deep Learning AMI."; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
echo "RAM: $(awk '/MemTotal/ {printf "%d GB", $2/1024/1024}' /proc/meminfo) | CPUs: $(nproc)"
df -h "$WS" | tail -1
PE="${PE:-1}"
if [ "$GPU_MEM" -lt 60000 ]; then
  echo "GPU has < 60 GB: prompt enhancer (Qwen 27B) will not fit -> PE=0"
  PE=0
fi
FREE_GB=$(df -BG --output=avail "$WS" | tail -1 | tr -dc 0-9)
NEED=70; [ "$PE" = 1 ] && NEED=95
# Only check before the big downloads; on a re-run after the weights are in, free space is lower on purpose.
if [ ! -f "$REPO_DIR/deploy/deps/checkpoints/JoyAI-Video-Edit/dit/joyai_video_edit_dit_1101_face++.pth" ]; then
  [ "$FREE_GB" -ge "$NEED" ] || { echo "Only ${FREE_GB} GB free on $WS, need ~${NEED} GB. Give the pod / EBS root volume more space (AWS: 200 GB recommended)."; exit 1; }
fi

# ---------------------------------------------------------------- 1. system packages
step 1 "System packages"
if ! command -v g++ >/dev/null || ! command -v git >/dev/null || ! command -v tmux >/dev/null; then
  # Fresh EC2 boots often hold the apt lock (cloud-init / unattended-upgrades): wait for it.
  $SUDO apt-get -o DPkg::Lock::Timeout=600 update -y
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y build-essential git curl tmux
fi
g++ --version | head -1

# ---------------------------------------------------------------- 2. conda (on the volume)
step 2 "Miniforge in $CONDA_DIR"
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$CONDA_DIR"
fi
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"

# ---------------------------------------------------------------- 3. repo
step 3 "Repo -> $REPO_DIR"
if [ -d "$REPO_DIR/.git" ]; then
  cd "$REPO_DIR"
  git remote set-url origin "$JOYAI_REPO" 2>/dev/null || true
  git fetch origin main --depth=1
  git checkout main
  git pull --ff-only origin main || true
else
  git clone --depth 1 "$JOYAI_REPO" "$REPO_DIR"
  cd "$REPO_DIR"
fi
git log -1 --format="repo commit: %h %cd" --date=short
mkdir -p "$LOG_DIR"

# ---------------------------------------------------------------- 4. python env
step 4 "Conda env + Python deps"
conda env list | awk '{print $1}' | grep -x "$ENV_NAME" >/dev/null || conda create -n "$ENV_NAME" python=3.10 -y
conda activate "$ENV_NAME"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --progress-bar off -r deploy/requirements.txt
python -m pip install --progress-bar off -r deploy/requirements-upscale.txt
python -m pip install --progress-bar off "huggingface_hub[cli]"
conda install -y -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8 \
  libcublas-dev libcusparse-dev libcusolver-dev
export CUDA_HOME=$CONDA_PREFIX
nvcc --version | grep release
# Prefer the image's system gcc as nvcc host compiler (conda's gcc 14 crashed on cutlass elsewhere).
CCBIN_FLAG=""
if [ -x /usr/bin/g++ ]; then export CC=/usr/bin/gcc CXX=/usr/bin/g++; CCBIN_FLAG="-ccbin=/usr/bin/g++"; fi

RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
JOBS=$(( RAM_GB / 6 )); [ "$JOBS" -gt "$(nproc)" ] && JOBS=$(nproc); [ "$JOBS" -gt 16 ] && JOBS=16; [ "$JOBS" -lt 1 ] && JOBS=1

# ---------------------------------------------------------------- 5. joyomni_ops (FP8 kernels)
step 5 "joyomni_ops (FP8 kernels)"
if python -c "import joyomni_ops, sys; sys.exit(0 if joyomni_ops.has_fp8() else 1)" 2>/dev/null; then
  echo "already installed with FP8"
else
  [ -d deploy/tmp/cutlass ] || git clone https://github.com/NVIDIA/cutlass.git deploy/tmp/cutlass
  git -C deploy/tmp/cutlass checkout dcf215af
  export JOYOMNI_OPS_CUDA_ARCHS=$(python -c "import torch; cc = torch.cuda.get_device_capability(0); print(f'{cc[0]}{cc[1]}a' if cc[0] >= 9 else f'{cc[0]}{cc[1]}')")
  echo "building for sm_$JOYOMNI_OPS_CUDA_ARCHS"
  rm -rf deploy/joyomni_ops/build
  JOYOMNI_OPS_CUTLASS_DIR="$REPO_DIR/deploy/tmp/cutlass" MAX_JOBS=$JOBS NVCC_APPEND_FLAGS="$CCBIN_FLAG" \
    python -m pip install -v --no-build-isolation ./deploy/joyomni_ops 2>&1 | tee "$LOG_DIR/build_joyomni_ops.log"
fi

# ---------------------------------------------------------------- 5b. SageAttention (RTX 5090 only)
# Other cards are faster on SDPA/FA4 (DEPLOYMENT.md section 2). The patch is required for CUDA graphs.
if [[ "$GPU_NAME" == *5090* ]]; then
  step 5b "SageAttention (RTX 5090)"
  if python -c "import sageattention" 2>/dev/null; then
    echo "already installed"
  else
    SAGE_DIR="$REPO_DIR/deploy/tmp/SageAttention"
    [ -d "$SAGE_DIR" ] || git clone https://github.com/thu-ml/SageAttention.git "$SAGE_DIR"
    git -C "$SAGE_DIR" checkout -f d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5
    git -C "$SAGE_DIR" apply "$REPO_DIR/deploy/sageattention-cudagraph-stream.patch"
    (cd "$SAGE_DIR" && TORCH_CUDA_ARCH_LIST=12.0 EXT_PARALLEL=4 MAX_JOBS=$JOBS \
      NVCC_APPEND_FLAGS="$CCBIN_FLAG --threads 8" python setup.py install) 2>&1 | tee "$LOG_DIR/build_sageattention.log"
    python -c "import sageattention"
  fi
fi

# ---------------------------------------------------------------- 6. prompt enhancer wheel
step 6 "Prompt enhancer (GPTQModel) PE=$PE"
if [ "$PE" = 1 ]; then
  if python -c "import gptqmodel" 2>/dev/null; then
    echo "already installed"
  else
    python -m pip install --progress-bar off --index-url https://pypi.org/simple/ \
      'https://github.com/ModelCloud/GPTQModel/releases/download/v6.0.3/gptqmodel-6.0.3%2Bcu128torch2.9-cp310-cp310-linux_x86_64.whl'
  fi
else
  echo "skipped"
fi

# ---------------------------------------------------------------- 7. weights
step 7 "Downloading weights"
CK=deploy/deps/checkpoints
mkdir -p "$CK"
hf download jdopensource/JoyAI-Video-Edit --repo-type model \
  --local-dir "$CK/JoyAI-Video-Edit" \
  --include "dit/joyai_video_edit_dit_1101_face++.pth" --include "vae/*"
hf download XiaomiMiMo/MiMo-VL-7B-RL-2508 --repo-type model \
  --local-dir "$CK/MiMo-VL-7B-RL-2508"
if [ "$PE" = 1 ]; then
  hf download btbtyler09/Qwen3.6-27B-GPTQ-4bit \
    --revision bcfe8a7ec20eec6ce67ded4669819ae77e73af3a \
    --local-dir "$CK/Qwen3.6-27B-GPTQ-Int4-FOEM"
fi
[ -f "$CK/face_detection_yunet_2023mar.onnx" ] || curl -fsSL -o "$CK/face_detection_yunet_2023mar.onnx" \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
bash deploy/scripts/download_end_upscale_weights.sh "$CK/upscale"

# ---------------------------------------------------------------- 8. verify
step 8 "Verify"
python - <<'PY' 2>&1 | tee "$LOG_DIR/verify.log"
import torch
print("torch", torch.__version__, "| gpu", torch.cuda.get_device_name(0), "| cc", torch.cuda.get_device_capability(0))
import joyomni_ops
print("joyomni_ops: OK | has_fp8 =", joyomni_ops.has_fp8())
try:
    import gptqmodel; print("gptqmodel (prompt enhancer): OK")
except Exception:
    print("gptqmodel: not installed (PE off)")
PY

# Marker that run_cloud.sh checks to skip setup next time.
date > "$REPO_DIR/deploy/.setup_done"

echo
echo "Setup finished ($GPU_NAME). Next:  bash $SCRIPT_DIR/run_cloud.sh 480"
