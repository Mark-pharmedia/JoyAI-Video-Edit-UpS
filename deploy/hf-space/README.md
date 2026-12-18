---
title: JoyAI Video Edit + Upscale (Docker)
emoji: 🎬
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
suggested_hardware: a10g-large
startup_duration_timeout: 3h
short_description: Fork with end-stage Real-ESRGAN upscale (480p edit → 1080 downlink)
---

# JoyAI-Video-Edit-UpS on Hugging Face (Docker GPU)

This folder is a **small Space repo**: it does not contain the full JoyAI tree.  
At **runtime** (with GPU) it clones [Mark-pharmedia/JoyAI-Video-Edit-UpS](https://github.com/Mark-pharmedia/JoyAI-Video-Edit-UpS) into `/data` and runs `joyai-cloud/setup_cloud.sh` + `run_cloud.sh`.

## Create your Space (step by step)

1. **New Space** on [huggingface.co/new-space](https://huggingface.co/new-space)  
   - SDK: **Docker**  
   - Hardware: **GPU** — at least **A10G large (48GB)** for 480p; **96GB class** for 720p + upscale + PE.  
   - Enable **Persistent storage** (`/data`) — required for weights and conda env.

2. **Push only this folder** as the Space git root (not the whole monorepo):

   ```bash
   cd deploy/hf-space
   git init && git add README.md Dockerfile entrypoint.sh .dockerignore
   git commit -m "HF Docker Space for JoyAI-Video-Edit-UpS"
   git remote add space https://huggingface.co/spaces/<your-user>/<your-space>
   git push -u space main
   ```

   Or: duplicate structure manually in the Space Files tab (upload these 4 files).

3. **Space → Settings → Variables** (optional):

   | Variable | Default | |
   |----------|---------|--|
   | `JOYAI_REPO` | `https://github.com/Mark-pharmedia/JoyAI-Video-Edit-UpS.git` | Private fork: use `https://<token>@github.com/...` or HF secret |
   | `JOYOMNI_END_UPSCALE_MODE` | `ai` | `off` / `classic` / `ai` |
   | `JOYOMNI_END_UPSCALE_WIDTH` | `1920` | |
   | `JOYOMNI_END_UPSCALE_HEIGHT` | `1080` | |
   | `PE` | `0` on &lt;60GB VRAM | Set `PE=1` only on 96GB+ |
   | `HF_TOKEN` | (set as Secret) | Faster Hub downloads |

4. First **Running** boot can take **1–2 hours** (conda, `joyomni_ops` build, checkpoints). Watch **Logs** for `Uvicorn running`.

5. Open the Space URL — same Web UI as cloud deploy (`/` WebSocket streaming).

## Why not point the Space at the full GitHub fork?

HF Docker Spaces expect a **`README.md` YAML header** at the **Space repo root**. The main fork `README.md` is the project doc, not Space config. This wrapper repo avoids merging those.

## Costs

GPU Space is **billed by hardware uptime** (+ persistent volume). Sleep settings reduce cost when idle.

## Troubleshooting

- **Build OK but app dies**: open Logs — usually missing `/data`, OOM, or setup incomplete. Rebuild after attaching storage.  
- **Port**: must listen on **7860** (`JOYOMNI_PORT` is set in `entrypoint.sh`).  
- **32GB GPU**: `PE=0`, `JOYOMNI_LOW_VRAM=1` is set automatically in `run_cloud.sh`; try `JOYOMNI_END_UPSCALE_MODE=classic` if OOM.