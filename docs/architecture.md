# 架構

一句話：**三個異構偵測器在同一張圖上各跑一次，用加權盒子融合（WBF）合併成 top-100，
再以 34 類 macro mAP@0.5 評分。** 本專案的增益幾乎全部來自「來源多樣性 + 融合權重取捨」，
不是來自單一更大的模型。

```
                    ┌──────────────────────────────────────────┐
   一張原始影像 ───▶│  前處理：ResizeMaxEdge(960) → letterbox  │
                    └──────────────────┬───────────────────────┘
                                       │ 960×960 tensor（BF16）
              ┌────────────────────────┼────────────────────────┐
              ▼                        ▼                        ▼
     ┌────────────────┐       ┌────────────────┐       ┌────────────────┐
     │   D-FINE-X     │       │    ECDet-X     │       │   RF-DETR-L    │
     │ HGNetv2 backbone│      │ EC-ViT backbone│       │ DINOv2 backbone│
     │ NMS 0.85       │       │ NMS 0.85       │       │ 原生 top-K     │
     └───────┬────────┘       └───────┬────────┘       └───────┬────────┘
             │ xyxy ∈ [0,1]           │                        │
             └─────────────┬──────────┴────────────────────────┘
                           ▼
              WBF  weighted_boxes_fusion
              weights [2.0, 2.0, 1.0]  iou_thr 0.85  conf_type avg
              skip_box_thr 0.001  →  top-100/圖  conf ≥ 0.001
                           ▼
              COCO JSON / CSV（image_filename,label_id,x,y,w,h,confidence）
                           ▼
              eval_map50.py：34 類 AP50 平均
```

## 1. 為什麼是這三個來源

| 來源 | 架構家族 | 定檔 checkpoint | 單模 mAP@0.5 |
|------|----------|-----------------|--------------|
| D-FINE-X | CNN（HGNetv2）+ DETR 式解碼器 | `models/dfine/weights/dfine_x_mdimg_epoch35_best.pth` | 0.7219 |
| ECDet-X | 邊緣計算導向（EC-ViT） | `models/ecdet/weights/ecdet_x_mdimg_best.pth` | 0.7091 |
| RF-DETR-L | ViT（DINOv2）+ DETR | `models/rfdetr/weights/checkpoint_best_ema.pth`（ep 21 EMA） | 0.6829 |

三者都從同一份 MDImageNet 訓練，但 backbone 與解碼方式屬於不同家族，
錯誤分布因此不重疊——這是 3 源融合能穩定贏過 2 源的前提。權重 **2:2:1** 直接把
較弱的 RF-DETR-L 降權，讓它貢獻「額外視角」而不是拉低整體置信度。

## 2. 模組職責

| 檔案 | 層 | 職責 |
|------|----|------|
| `ensemble/scripts/optimized_inference.py` | 融合推論（LIVE） | batch=8 推理、`torch.compile`、EMA 手動載入、WBF、輸出 CSV；內建 F4 SHA256 覆寫防護 |
| `infer_submit.py` | 融合推論（單圖迴圈版） | 同參數的另一條實作路徑，附 S1–S4 預提交檢查（權重存在、設定可讀、快取齊備、WBF 參數相符） |
| `ensemble/scripts/eval_letterbox_dfine.py` | 驗證 | 以與訓練一致的 letterbox 前處理做 D-FINE val 推理，並把框還原到原圖座標 |
| `ensemble/scripts/smoke_letterbox_loader.py` | 驗證 | 一個 letterbox batch 的 smoke test，斷言輸出為 960×960、右下補零、框在 [0, 1] |
| `eval_map50.py` | 評估 | 指標實作 + 四關自洽性測試 |
| `scripts/fetch_data.py` | 資料 | 讀 `data/MANIFEST.json` 做指引、建目錄、下載可驗證權重、SHA256 核對 |
| `configs/` | 設定 | 34 類 taxonomy、類別對映、LIVE 切分 id、送進上游的訓練 yml |
| `research/scripts/` | 研究支線 | 探針 #1–15：EDA、 Dense Copy-Paste、增強校準、RF-DETR 重訓、SAM2 mask |
| `archive/` | 失敗線 | 擱置實驗的腳本快照（不保證可執行，見 `archive/README.md`） |

## 3. 契約（程式碼為權威來源）

這些值是「改了就會讓已記錄成績失效」的契約常量，讀自
`ensemble/scripts/optimized_inference.py:63-78` 與 `infer_submit.py`：

| 常量 | 值 | 約束 |
|------|-----|------|
| `INFER_SIZE` | 960 | 三個來源共用同一輸入尺度，否则融合前的座標體系不一致 |
| `NMS_IOU` | 0.85 | 每模、類別感知的預合併 |
| `WBF_WEIGHTS` | `[2.0, 2.0, 1.0]` | 順序固定 D-FINE : ECDet : RF-DETR-L |
| `WBF_IOU_THR` | 0.85 | 實測 iou_thr ≥ 0.90 時融合具 identity 性（|Δ| ≤ 0.001） |
| `WBF_CONF_TYPE` | `avg` | 非 `max`；影響置信度分布與逐類閾值行為 |
| `WBF_SKIP_BOX_THR` | 0.001 | 低分框在此之前丟棄 |
| `CONF_FLOOR` / `MAX_DETS_PER_IMG` | 0.001 / 100 | 提交規格為每圖 top-100 |
| `GATE_TARGET` / `GATE_TOL` | 0.7659 / 0.005 | val 閘門，超出即視為管線漂移 |
| `F4_ANCHOR_SHA256` | `ff8587d7…ffe58` | 定檔提交檔指紋，覆寫會被拒絕 |

WBF 的輸入必須先正規化到 **[0, 1]**。這是最貴的一次修復：舊版傳 pixel 座標，
被 `ensemble-boxes` clamp 成零面積框而全數跳過，表面看是「融合沒效果」，
實際是座標體系錯了（修復記錄見 `docs/ENSEMBLE.md` F3）。

## 4. 訓練側的兩個關鍵設計

**Letterbox 而非直接 resize。** 海廢目標的長寬比極端（漁網細長、瓶蓋近正方），
直接拉到 960×960 會讓細長物體變形。訓練與推論因此共用
`ResizeMaxEdge(960) → PadToSize(右下補零)`，並由 `smoke_letterbox_loader.py`
把這個前處理鎖成可執行斷言，避免訓練與推論悄悄分岔。

**EMA 必須手動取出。** D-FINE 與 ECDet 的 checkpoint 都把 EMA 權重放在
`checkpoint['ema']['module']`。若直接載入 `model` 鍵，預測會退化到只剩約 30 類
（`docs/ENSEMBLE.md` F1 記錄的實際症狀）。LIVE 載入函式因此顯式偏好 EMA，
並在找不到時才退回 `model`。

## 5. 邊界：不在 LIVE 裡的東西

| 路線 | 狀態 | 量化結果 |
|------|------|----------|
| SAHI 切片推論 | 關閉 | 全量 mAP 0.306 / 雙路徑 0.5723，皆遠低於 no-sliced 0.7215 |
| TTA（水平翻轉、多尺度） | 關閉 | 6 源 best 0.7641 < 門檻 0.7689 |
| 蒸餾進 RF-DETR | 暫停 | 續訓後 harness mAP 0.6475，較閘門 0.6929 低 0.0454 |
| 偽標籤微調 | 取消 | 3 輪重試最多 39 框／11 類（目標 2,000 框／25 類） |
| 預測端事後過濾 | 無效 | ΔmAP −0.0026，刪 19% 預測但關鍵類 AP 完全不動 |
| 1,120 px 解析度 | 無增益 | 與 960 px 同分（0.6475） |

細節與推論見 [`negative-results.md`](negative-results.md)。

## 6. 資料流與可信度分層

```
MDImageNet 官網標註（train_label.json，15,127 圖／32,189 標註／34 類）
        │  configs/splits/split_{train,val}.json  ← 隨倉的權威切分
        ▼
   data/splits/{val.json, train_dcp.json}          ← LIVE 訓練與評估輸入
        │
        ├─ research/data/unified/*                 ← 探針用的另一套 stratified 切分
        └─ research/data/external_dense_cp_bank/    ← 外部物件圖庫（僅供合成）
```

`configs/splits/` 是隨倉附上、可直接核對的 partition 定義；
`research/data/unified/` 則是 `yolo2coco.py` 以 seed=42 另行做出的切分，
與 LIVE split 只有 133 張重疊。兩者是不同的分割，不是新舊版本——
這條區別寫在 `data/MANIFEST.json` 的 `policy.split_definitions`，
避免後續讀者拿兩套數字互相對照。
