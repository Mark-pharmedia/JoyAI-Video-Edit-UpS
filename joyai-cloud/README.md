# JoyAI-Video-Edit 啟動（含 End-stage Upscale fork）

## 檔案放法
兩個腳本放在同一個資料夾（也可直接用 repo 內的 `joyai-cloud/`）：
```
~/joyai-cloud/
├── run_cloud.sh
└── setup_cloud.sh
```

預設會 clone **`Mark-pharmedia/JoyAI-Video-Edit-UpS`** 到 `$WS/JoyAI-Video-Edit`（可改 `JOYAI_REPO=...`）。

## 啟動
```bash
tmux new -s joy
bash ~/joyai-cloud/run_cloud.sh 480   # 或 720（96GB GPU）
```

首次執行會自動跑 `setup_cloud.sh`（含 Real-ESRGAN x2 權重與 `spandrel`）。

## End-stage upscale（下傳畫面）
JoyAI **推理**仍用 480p/720p；**下傳預覽**可在 VAE 解碼後做升頻（展場 1080 牆）。

`run_cloud.sh` 預設（tile / 輸出尺寸依解碼畫面自動選，可用環境變數覆寫）：

| 變數 | 預設 | 說明 |
|------|------|------|
| `JOYOMNI_END_UPSCALE_MODE` | `ai` | `off` / `classic` / `ai`（UI 也可切） |
| `JOYOMNI_END_UPSCALE_WIDTH` / `HEIGHT` | `auto` | 未設：x2 若塞得進 1920×1080 就用 x2（480p→1680×960），否則 letterbox 到 cap（720p→1080）。`0` = 跟解碼一樣大 |
| `JOYOMNI_END_UPSCALE_TILE` | `auto` | 未設：先全圖，OOM 再 512、256。`0` = 強制全圖 |
| `JOYOMNI_END_UPSCALE_PRELOAD` | `1` | 啟動時預載 SR 模型 |

關閉升頻對照：
```bash
JOYOMNI_END_UPSCALE_MODE=off bash ~/joyai-cloud/run_cloud.sh 480
```

僅演算法路徑（較快、無 extra VRAM）：
```bash
JOYOMNI_END_UPSCALE_MODE=classic bash ~/joyai-cloud/run_cloud.sh 480
```

## 測試 JoyAI + upscale（建議流程）

JoyAI 需要 **NVIDIA GPU**（M1 本機無法跑完整串流）。在 **AWS g7e**（或 RunPod 96GB 級）上：

### 1. 準備機器
```bash
# 從本機把腳本拷到 EC2（或在機器上 git clone fork 後用 repo 內 joyai-cloud/）
scp -i key.pem -r joyai-cloud ubuntu@<EC2_IP>:~/
```

若 `$WS/JoyAI-Video-Edit` 已是**舊的 upstream** clone，先刪掉或手動 `git pull` 你的 fork，否則沒有 upscale 程式碼：
```bash
cd ~/workspace/JoyAI-Video-Edit   # 或 /workspace/JoyAI-Video-Edit
git remote -v
git pull origin main
bash deploy/scripts/download_end_upscale_weights.sh deploy/deps/checkpoints/upscale
```

### 2. 第一次啟動（含 setup，約 1–2 小時）
```bash
tmux new -s joy
bash ~/joyai-cloud/run_cloud.sh 480
```

日誌裡應出現：
- `#####[STREAM] end-upscale: ai -> 1920x1080 ...`
- 若 AI 有載入：`end-upscale AI preloaded on cuda`
- 最後：`Uvicorn running`

本機瀏覽器（SSH tunnel）：
```bash
ssh -i key.pem -L 8080:localhost:8080 ubuntu@<EC2_IP>
# 開 http://localhost:8080/
```

### 3. A/B 對照（同一台 GPU）
| 輪次 | 指令 | 預期 |
|------|------|------|
| A | 預設 `run_cloud.sh 480` | 下傳約 **1080p**，細節較銳 |
| B | `JOYOMNI_END_UPSCALE_MODE=off bash ~/joyai-cloud/run_cloud.sh 480` | 下傳約 **840×480**，較糊 |

兩輪都用 webcam、同一條 edit prompt；全螢幕看輸出畫面，或開錄影比對。

### 4. 若 AI 失敗
日誌會出現 `end-upscale AI fallback classic`；檢查權重：
`ls -lh $WS/JoyAI-Video-Edit/deploy/deps/checkpoints/upscale/RealESRGAN_x2plus.pth`

### 5. 效能調校
自動路徑會先全圖 SR；OOM 才切 tile。若仍明顯掉幀：`JOYOMNI_END_UPSCALE_TILE=256` 或 `MODE=classic`。輸出尺寸可強制 `JOYOMNI_END_UPSCALE_WIDTH=1920 JOYOMNI_END_UPSCALE_HEIGHT=1080`。

若舊 tmux/shell 還留著先前的 `JOYOMNI_END_UPSCALE_WIDTH=1920` / `TILE=512`，先 `unset` 這三個變數才會走自動。