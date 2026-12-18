#!/usr/bin/env bash
# Download Real-ESRGAN x2+ weights for JOYOMNI_END_UPSCALE_MODE=ai
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:-$HERE/../deps/checkpoints/upscale}"
mkdir -p "$DEST"
URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
OUT="$DEST/RealESRGAN_x2plus.pth"
if [ -f "$OUT" ]; then
  echo "Already present: $OUT"
  exit 0
fi
echo "Downloading $URL -> $OUT"
curl -fL "$URL" -o "$OUT"
ls -lh "$OUT"