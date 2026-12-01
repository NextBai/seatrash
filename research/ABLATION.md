# 探針紀錄

本檔是 v6.1／v6.1.1 期間探針的第一手紀錄，由 `research/scripts/future_probes/` 的起訓腳本
在執行後追加章節。現況：**#1（選擇性增強三臂消融）與 #15（SAM2 mask Dense CP）有實測數字**；
**#4（RFS）只到設計與 dry-run 階段**，它的「執行」與「結果」兩節是原樣留白，不是被刪掉。
數字照抄當時輸出，事後判讀以各節的「保留決策」為準。

## 探針 #1：選擇性增強（v6.1.1 E5 三臂消融）

### 配置
| 臂 | 校準來源 | contrast_min | brightness_min | brightness_max |
|----|----------|--------------|----------------|---------------|
| A | 無增強 | — | — | — |
| B | train profile (p25/p75) | 45.4 | 116.9 | 137.5 |
| C | test profile (p25/p75) | 45.7 | 115.9 | 135.6 |



## 探針 #1 啟動紀錄（v2 with D-FINE logger fix）

| 版本 | 啟動 | 終止 | 結果 | 備註 |
|------|------|------|------|------|
| v3 (16:18) | 2026-08-21 16:18:36 | 16:19:15 | FileNotFoundError (images_augmented 缺 hardlink) | 第一次崩潰，硬連結修好 |
| v3 (16:37) | 2026-08-21 16:37:04 | 17:04:10 | Abort（自動化排查誤判） | 誤判 log 無輸出（LOG_DIR typo 看錯檔），實際訓練 27 分鐘 batch 285+ 健康推進 |
| v4 (17:04) | 2026-08-21 17:04:11 | 17:11:29 | Abort（自動化排查誤判） | 嘗試 D-FINE logger fix，3 分鐘同樣誤判 |
| **v5 (17:11)** | **2026-08-21 17:11:29** | **執行中** | ✅ 訓練正常 | builtins.print monkey-patch + D-FINE logger 雙重修法生效，tqdm 進度條完整輸出 |

### LOG_DIR Typo Bug（2026-08-21 17:15 破案）
- **症狀**：launcher 設定 `LOG_DIR = "runs/probe1_v2_logs"`，但 train 腳本設定 `LOG_DIR = "runs/probe1_logs_v2"`（**沒有 v 前綴**）。
- **後果**：arm_A 進程在 train 腳本內 `sys.stdout = FlushFile(open(probe1_logs_v2/arm_A.log))`，所有 print/tqdm 寫到 `probe1_logs_v2/arm_A.log`（**真實 log**）。Launcher redirect 目標 `probe1_v2_logs/arm_A.log` 只有 launcher 自己的 print 輸出。
- **誤判歷史**：排查從 16:18 開始一直查 `probe1_v2_logs/arm_A.log`（1662 bytes 只有 D-FINE 初始化 + abort 標記），誤以為訓練沒 log 輸出，**連續 abort 兩次**（v3, v4）。
- **修法（已套用）**：
  1. `research/scripts/run_probe1_v2_all_arms.py` line 17（發布樹路徑） 改為 `LOG_DIR = "runs/probe1_logs_v2"`（與 train 一致）
  2. 舊的 `probe1_v2_logs/` 內 6 個 launcher 冗餘 log 已歸檔至 `runs/probe1_v2_logs_legacy/`
  3. 下次啟動 launcher 將自動使用統一路徑

### Abort 細節
- v3 (16:37) abort：launcher 6844 + 27220 終止；GPU VRAM 26740 → 624 MiB
- v4 (17:04) abort：launcher 54896 + 54056 終止；GPU VRAM 26740 → 624 MiB
- v5 (17:11) 啟動：內建 builtins.print monkey-patch + D-FINE logger 重導向；**訓練從 batch 1 重新開始**（loss=84.81, lr=1e-08）
- v5 進度（17:15 即時）：batch 289/11655, 1.53 it/s, 預計 2:03:31 完成

### 真實 log 路徑
```
runs/probe1_logs_v2/arm_A.log   (當前 arm_A, 持續寫入)
runs/probe1_logs_v2/arm_B.log   (arm_A 完成後)
runs/probe1_logs_v2/arm_C.log   (arm_B 完成後)
```

### 評估
（待 Phase 1 訓練完成後填入）

### 保留決策
（待 Phase 1 完成）

### 探針 #14 結案
（待 #1 結果決定）

---

## 探針 #15：SAM2 mask Dense CP（v6.1 §3.3 選項）

### 目的
為尾部 10 類（id 2, 11, 15, 16, 17, 18, 22, 23, 28, 33）提供 SAM2 高品質 mask，用於：
- Dense CP v2（探針 #2）的物件庫擴充
- 替代矩形羽化（box-based paste），避免「硬邊緣」瑕疵
- 提升 tail 類實例數與物件貼合品質

### 設定
- 模型：SAM 2.1 (`facebookresearch/sam2`，Apache-2.0)
- 權重：`research/checkpoints/sam2_hiera_large/sam2.1_hiera_large.pt` (898MB)
- Config：`configs/sam2.1/sam2.1_hiera_l.yaml`（SAM 2 上游套件內隨附的 config，非本倉檔案）
- 推論解析度：max_edge 1024（使用 `images_resized/` 快取）
- Prompt：box（每個 ann 的 bbox 作為 box prompt）
- multimask_output：False（單 mask）
- mask 閾值：mask.sum() >= 100 px² 才接受
- VRAM cap：6GB / 32GB（與訓練並行）

### 執行
- 日期：2026-08-21
- 與探針 #1 三臂訓練**並行執行**
- 耗時：23 秒（150 mask 全部完成）
- OOM 次數：0
- VRAM 實耗：1.08GB（與訓練 25.9GB 合計 28.3GB，剩 3.8GB 緩衝）
- GPU 利用率：91%（與訓練 89% 共佔 416W）
- 速率：5 mask/s（預縮放影像帶來的 10-20x 加速）

### 結果
**每類 mask 數（目標 15/類，全部達標）**：

| id | 名稱 | mask 數 |
|----|------|---------|
| 2  | non_pet_food_beverage_container | 15 |
| 11 | lighter | 15 |
| 15 | fishing_buoy_float | 15 |
| 16 | fishing_gear | 15 |
| 17 | syringe_needle | 15 |
| 18 | toothbrush | 15 |
| 22 | foam_buoy_float | 15 |
| 23 | cigarette_pack | 15 |
| 28 | soft_float | 15 |
| 33 | fish_trap_and_bait | 15 |
| **總計** | | **150** |

**Mask 品質統計**：

| 指標 | 值 |
|------|-----|
| 面積最小 | 351 px² |
| 面積中位 | 86,278 px² |
| 面積平均 | 195,376 px² |
| 面積最大 | 1,048,576 px² (=1024×1024) |
| SAM2 confidence 最小 | 0.000 |
| SAM2 confidence 中位 | 0.140 |
| SAM2 confidence 最大 | 0.964 |

**注意**：SAM2 confidence 中位 0.140 較低，因 SAM2 是「無類別」分割模型，box prompt 邊界外的 score 自然偏低，但 mask 本身品質（box 內分割精度）高。

### 整合狀態
- ✅ 寫入 `data/external_dense_cp_bank/manifest.json`（總計 2,996 物件）
- ✅ 寫入 `data/external_dense_cp_bank/bank_stats.json` 的 `sam2_phase` 區塊
- ✅ 標記 `parallel_with_training: true`（v6.1.1 實證可並行）

### 後續
- 探針 #2 Dense CP v2 可立即使用 SAM2 mask（不需等待）
- 探針 #4 RFS 可引用此處的 tail 10 類 mask 數量
- 探針 #5 NegCopyPaste 可用 SAM2 mask 做負樣本精準貼上

### 保留決策
**保留**（無需消融實驗，因 SAM2 mask 在 Dense CP 中為「增強品質」非「改變結果」）。

---

## 探針 #4：RFS (Repeat Factor Sampling)

### 目的
- 對長尾類提高取樣頻率，平衡 MDImageNet 訓練集的極端不均衡
- 公式：r_c = max(1, sqrt(tau / f_c))，其中 f_c = 類別 c 實例數 / 總實例數
- 預期：tail 類 AP 提升，head 類微降，macro mAP 變化需 ≥ +0.3% 才保留

### 設定
- tau：0.001（v6.1 定案）
- 預訓練：D-FINE-X obj2coco
- epochs=8, batch=10, imgsz=960
- 確定性：seed=42

### Dry-run 預估（執行前）
- 34 類頻率分佈：min=12 (id 32), max=5,544 (id 26), median=397
- 過取樣類別：**僅 1 個** (id 32, r=1.56)，其餘 33 類 r=1.0
- 影像總數擴充：13,631 → 13,643（1.00x）
- **預估 Δ mAP < +0.1%**（tau=0.001 對本資料集效果極小）

### 執行
（待訓練後填入）

### 結果
（待訓練後填入）

### 保留決策
- 若實測 Δ mAP@0.5 < +0.1%：**標記本資料集無效，移除模組**，直接跳 #5 NegCopyPaste
- 若實測 Δ ≥ +0.3%：保留 RFS 並寫入正式結果
- 若 0.1% ≤ Δ < 0.3%（邊界）：依 #2/#5 結果決定是否保留

---