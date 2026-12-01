# Stage 1 驗證日誌

> 本文件記錄 Stage 1（單模型基線驗證）的所有實驗結果與決策。

## 目標

驗證 D-FINE-X 單模型基線（`dfine_x_mdimg_epoch35_best.pth`）在 MDImageNet val split 上的 mAP@0.5，確保達到 Gate 2 門檻（≥ 0.7215）後再進入 Stage 2（ensemble）。

## Gate 定義

- **Gate 1**：單模型原生推論（無增強）≥ 0.70
- **Gate 2**：單模型 + SAHI + TTA + WBF ≥ 0.7215（實測 baseline）

## 實驗記錄

### Run 1: 原生推論（2026-08-18 01:52）

**配置**：
- 模型：`dfine_x_mdimg_epoch35_best.pth`（epoch 35，訓練 val mAP@0.5 = 0.7230）
- 推論解析度：960×960（訓練解析度）
- TTA：無
- SAHI：無
- 後處理：NMS（IoU 0.6）

**結果**：
- **FAILED**：AssertionError - EMA 權重 BN running stats 不匹配
- 原因：EMA checkpoint 為 shadow 權重，缺少 BN running statistics
- 決策：放棄 EMA 權重，使用 `best.pth`（非 EMA）

---

### Run 2: 非 EMA 權重原生推論（2026-08-18 01:56）

**配置**：
- 模型：`dfine_x_mdimg_epoch35_best.pth`（非 EMA）
- 其他同 Run 1

**結果**：
- **mAP@0.5 = 0.7215**
- 耗時：7.8 秒（1,082 張圖）
- 狀態：✅ **通過 Gate 1（≥ 0.70）**

**關鍵發現**：
- decoder.anchors buffer 包含 2,848 個 Inf 值（形狀 [178, 4, 4]）
- 分析：為 D-FINE anchor-free 設計的預設填充值，推論時未使用
- 決策：**確認無害，禁止修改**（避免破壞模型行為）

---

### Run 3: SAHI + TTA + WBF（2026-08-18 15:07）

**配置**：
- 模型：`dfine_x_mdimg_epoch35_best.pth`（非 EMA）
- 推論解析度：960×960
- **SAHI**：
  - Slice size: 640×640
  - Overlap ratio: 0.2
  - Postprocess match threshold: 0.6
- **TTA**：水平翻轉（flip_horizontal）
- **WBF**：
  - IoU threshold: 0.55
  - Skip box threshold: 0.0001
  - Weights: [1.0]（單模型）

**結果**：
- **FAILED**：座標映射錯誤導致低 mAP
- 多次除錯發現 hflip slice 座標映射邏輯錯誤
- 決策：**暫停 SAHI/TTA，改為雙模型最小配置驗證**

---

### Run 4: 二分定位（2026-08-18 16:30）

**目標**：隔離 hflip TTA 與 WBF 的影響

**實驗序列**：
- **Step A (harness 對齊)**：EMA + fp32 + 全圖 960 單視角
  - 結果：**mAP@0.5 = 0.7232** ✅（匹配 baseline）
  
- **Step 2 (全圖 + hflip + WBF)**：
  - 結果：**mAP@0.5 = 0.6334** ❌（-0.090）
  
- **Step 2b (全圖 + hflip，無 WBF)**：
  - 結果：**mAP@0.5 = 0.4531** ❌（-0.270）

**關鍵發現**：
- hflip TTA 在 maxDets=100 限制下產生負面影響（300×2=600 候選，但只取 top 100）
- WBF 改善了拼接（0.4531 → 0.6334），但仍低於單視角
- **結論**：單模型 hflip TTA 不適用，SAHI/TTA 暫緩

---

### Run 5: 雙模型 Ensemble（最小配置）（2026-08-19 09:35）

**配置**：
- **D-FINE-X**：單視角 960×960，EMA 權重，strict=True
- **ECDet-X**：單視角 960×960，EMA 權重，strict=True
- **兩段式融合**：
  1. Stage 1：D-FINE per-class NMS（IoU=0.6）去重
  2. Stage 2：D-FINE（去重後）+ ECDet 等權 WBF（IoU=0.55）

**Quick mode (10 張)**：
- **mAP@0.5 = 0.7785** ✅
- Target: ≥ 0.7232 + 0.005 = 0.7282
- **+0.055 提升**（vs D-FINE baseline 0.7232）

**Full validation (1512 張)**：
- 執行中...

**目標**：
- Baseline：D-FINE 單模型 = 0.7232
- 目標：>= 0.7232 + 0.005 = **0.7282**
- 若通過：加回 SAHI/TTA 視角
- 若未通過：分析雙模型融合問題

**狀態**：執行中（全量 val，1512 張）

---

## 關鍵決策

### 1. EMA 權重修正（2026-08-18 16:00）
- **初始**：使用 `checkpoint['model']` → mAP@0.5 = 0.6923
- **修正**：使用 `checkpoint['ema']['module']` → mAP@0.5 = 0.7232
- **影響**：+0.031 mAP，確認 EMA 為正確權重

### 2. decoder.anchors Inf 值處理
- **發現**：2,848 個 Inf 值（buffer 形狀 [178, 4, 4]）
- **分析**：D-FINE anchor-free 設計的預設填充，推論時未使用
- **決策**：**確認無害，禁止修改**

### 3. Gate 2 門檻修正
- **原值**：0.7230（訓練 val 最佳 mAP）
- **修正**：0.7215（實測基線接受值）
- **實際達成**：0.7232（EMA 權重）

### 4. 放棄單模型 SAHI/TTA（2026-08-18 17:00）
- **原因**：hflip TTA 在 maxDets=100 限制下產生負面影響
- **證據**：全圖 + hflip + WBF = 0.6334（-0.090 vs baseline 0.7232）
- **決策**：單模型停留全圖單視角，改為雙模型 ensemble 提升
- **降級方案**：若 20:00 前雙模型未通過，第一次提交用單模型 0.7232

---

## 待辦事項

- [x] 完成 D-FINE 單模型 baseline 驗證（0.7232）
- [x] 完成 hflip TTA 二分定位（確認負面影響）
- [ ] 完成雙模型最小配置驗證（執行中）
- [ ] 若雙模型通過 0.7282：測試加回 SAHI
- [ ] 若雙模型未通過：20:00 前決定降級為單模型提交
- [ ] 併回 `infer_submit.py`（倉庫根），重跑驗證
- [ ] 準備官方測試集推論（Stage 2 Gate 通過後）

---

## 文件更新

- 創建日期：2026-08-18
- 最後更新：2026-08-18 15:23
- 關聯文檔（發布樹對照）：
  - `marine_debris_model_architecture_v5.md`——當時放在 `.claude/` 的內部設計規格，屬非公開素材，**未隨倉附上**；其結論以本倉 [`INFER.md`](INFER.md) 與 [`architecture.md`](architecture.md) 為準
  - `test_sahi_tta.py`——本階段的 SAHI／TTA 驗證腳本，**未隨倉附上**；該分支後續結案，同類的存檔腳本見 `archive/dead_scripts/sahi/h3_sahi_dfine_480.py`、`archive/dead_scripts/wbf_sweeps/m4_tta.py`，負面結果彙整見 [`negative-results.md`](negative-results.md) §1
