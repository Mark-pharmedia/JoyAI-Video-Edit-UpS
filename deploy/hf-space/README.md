---
title: JoyAI Video Edit + Upscale (Docker)
emoji: 🎬
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
suggested_hardware: rtx-pro-6000
startup_duration_timeout: 3h
short_description: Real-time AI video editing with 1080p upscaled output
---

# JoyAI-Video-Edit-UpS on Hugging Face (Docker GPU)

This folder is a **small Space repo**: it does not contain the full JoyAI tree.  
At **runtime** (with GPU) it clones [Mark-pharmedia/JoyAI-Video-Edit-UpS](https://github.com/Mark-pharmedia/JoyAI-Video-Edit-UpS) into `/data` and runs `joyai-cloud/setup_cloud.sh` + `run_cloud.sh`.

## Create your Space (step by step)

1. **New Space** on [huggingface.co/new-space](https://huggingface.co/new-space)  
   - SDK: **Docker**  
   - Visibility: **Private** (the server handles one user at a time and has no login).
   - Hardware: **1x Nvidia RTX PRO 6000** (96 GB). A10G (24 GB) is too small: low-VRAM mode peaks at about 28 GB.
   - Storage: none needed for a first test. The disk is ephemeral, so every restart (including wake from sleep) repeats the full setup.

2. **Push only this folder** as the Space git root (not the whole monorepo):

   ```bash
   # run from the root of this repo
   git clone https://huggingface.co/spaces/<your-user>/<your-space> ../joyai-space
   cp deploy/hf-space/{README.md,Dockerfile,entrypoint.sh,.dockerignore} ../joyai-space/
   cd ../joyai-space
   git add -A && git commit -m "HF Docker Space for JoyAI-Video-Edit-UpS" && git push
   ```

3. **Space → Settings → Variables** (optional):

   | Variable | Default | |
   |----------|---------|--|
   | `JOYAI_REPO` | `https://github.com/Mark-pharmedia/JoyAI-Video-Edit-UpS.git` | Private fork: use `https://<token>@github.com/...` or HF secret |
   | `JOYOMNI_RES` | `480` | `480` or `720`. 480 = 840×480 @ 24fps. Set `720` for 1248×720 @ 16fps (needs ~96 GB) |
   | `JOYOMNI_END_UPSCALE_MODE` | `ai` | `off` / `classic` / `ai` |
   | `JOYOMNI_END_UPSCALE_WIDTH` / `HEIGHT` | auto | unset = x2 if it fits 1080p, else letterbox to 1920×1080 |
   | `PE` | `0` | `1` installs the local prompt enhancer (96 GB GPU, about 20 GB more to download) |
   | `HF_TOKEN` | (set as Secret) | Faster Hub downloads |

4. First **Running** boot can take **1–2 hours** (conda, `joyomni_ops` build, checkpoints). Watch **Logs** for `Uvicorn running`.

5. Open the Space URL — same Web UI as cloud deploy (`/` WebSocket streaming).

## Why not point the Space at the full GitHub fork?

HF Docker Spaces expect a **`README.md` YAML header** at the **Space repo root**. The main fork `README.md` is the project doc, not Space config. This wrapper repo avoids merging those.

## Costs

The GPU is **billed while Starting and Running**, so first-boot setup is billed too. Upgraded hardware never sleeps by default: **pause the Space when you finish**, and set a sleep time as a safety net.

## Troubleshooting

- **Build OK but app dies**: open Logs — usually out of memory or an incomplete setup.  
- **Port**: must listen on **7860** (`JOYOMNI_PORT` is set in `entrypoint.sh`).  
- **32GB GPU**: `PE=0`, `JOYOMNI_LOW_VRAM=1` is set automatically in `run_cloud.sh`; try `JOYOMNI_END_UPSCALE_MODE=classic` if OOM.
