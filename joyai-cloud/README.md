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

`run_cloud.sh` 預設（可用環境變數覆寫）：

| 變數 | 預設 | 說明 |
|------|------|------|
| `JOYOMNI_END_UPSCALE_MODE` | `ai` | `off` / `classic` / `ai` |
| `JOYOMNI_END_UPSCALE_WIDTH` | `1920` | 0 = 與解碼尺寸相同 |
| `JOYOMNI_END_UPSCALE_HEIGHT` | `1080` | 同上 |
| `JOYOMNI_END_UPSCALE_TILE` | `512` | AI 分塊推理；顯存緊可改 `256` |
| `JOYOMNI_END_UPSCALE_PRELOAD` | `1` | 啟動時預載 SR 模型 |

關閉升頻對照：
```bash
JOYOMNI_END_UPSCALE_MODE=off bash ~/joyai-cloud/run_cloud.sh 480
```

僅演算法路徑（較快、無 extra VRAM）：
```bash
JOYOMNI_END_UPSCALE_MODE=classic bash ~/joyai-cloud/run_cloud.sh 480
```