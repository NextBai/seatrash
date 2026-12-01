# Inference Pipeline 復刻指南

**LIVE 定檔**：3 源 WBF **2:2:1**（D-FINE : ECDet : RF-DETR-L），iou=0.85，conf=avg。  
**Val mAP@0.5**：H1 **0.7659**；F3 gate **0.7624**。  
**F4 上傳**：`ensemble/outputs/f4_test_submission/submission_3src_wbf.csv` → **0.7416315**（2026-08-21 00:35:28）。

2 源 1:1（0.7568）是 U5 歷史基線，已被 H1 取代。SAHI / TTA / 蒸餾不進這條管線。

---

## 1. Environment

```bash
python3.12 -m venv ~/sea-trash-env
# Windows: py -3.12 -m venv .venv
pip install -r requirements.lock
```

| 套件 | 版本 | 用途 |
|------|------|------|
| torch | 2.11.0+cu128 | PyTorch + CUDA 12.8 |
| torchvision | 0.26.0+cu128 | Image transforms + NMS |
| ensemble-boxes | 1.0.9 | WBF |
| pycocotools | 2.0.8 | COCO eval |
| rfdetr | 1.9.3 | RF-DETR-L（必須 pin） |

本機：RTX 5090 32GB，BF16 AMP。AWS g6.xlarge 僅最終重現。

---

## 2. Model Weights（LIVE）

| 模型 | 路徑 | 備註 |
|------|------|------|
| D-FINE-X | `models/dfine/weights/dfine_x_mdimg_epoch35_best.pth` | HGNetv2-X，EMA `checkpoint['ema']['module']` |
| ECDet-X | `models/ecdet/weights/ecdet_x_mdimg_best.pth` | ECViT-X |
| RF-DETR-L | `models/rfdetr/weights/checkpoint_best_ema.pth` | Z3 v3 ep21 EMA |

Config：

- D-FINE：`external/D-FINE/configs/dfine/custom/objects365/dfine_hgnetv2_x_mdimg.yml`
- ECDet：`external/EdgeCrafter/ecdetseg/configs/ecdet/ecdet_x_mdimg.yml`

授權皆 Apache-2.0，見 `SOURCES.md`。H4 / G4 失敗權重在 `archive/failed_weights/`，不要載入。

---

## 3. Data

| 用途 | 路徑 |
|------|------|
| Val JSON | `data/splits/val.json` |
| Val 影像 | `data/splits/images/val/`（1,512） |
| 測試集 | 主辦 prelim test（2,092 張，禁人工檢視） |
| Val 三模快取 | `ensemble/outputs/cache/{dfine,ecdet,rfdetr_l}_cache.json` |

`data/` 與 `Data/` 在 Windows 是同一目錄。LIVE val 在 `data/splits/`。訓練原圖在 `research/data/MDImageNet/images/`。

---

## 4. LIVE 推論流程

```
Input image
    ├─ D-FINE-X  960×960  NMS 0.85
    ├─ ECDet-X   960×960  NMS 0.85
    └─ RF-DETR-L 960×960  NMS 0.85
              │
              ▼
     WBF 2:2:1  iou=0.85  conf=avg  skip=0.001
              │
              ▼
     top-100 / image, conf ≥ 0.001
              │
              ▼
     CSV: image_filename,label_id,x,y,w,h,confidence
```

規格要求 `x,y,w,h` 為 **int**。F4 當時寫出的是 **float**（仍是 0.7416315 那份）。若重交，應 round 成 int。

### 命令

```bash
# 測試集（F4 同管線）
python ensemble/scripts/optimized_inference.py --mode test

# 驗證集閘門
python ensemble/scripts/optimized_inference.py --mode val

# 任意目錄
python infer_submit.py --input <image_dir> --output <predictions.json>
```

`infer_submit.py` 寫死：`WBF_WEIGHTS = [2.0, 2.0, 1.0]`，`WBF_IOU_THR = 0.85`，`WBF_CONF_TYPE = "avg"`。

WBF 輸入必須先正規化到 **[0, 1]**（F3 修過：pixel 座標會被 clamp 成零面積）。

---

## 5. 定檔參數

| 參數 | 值 |
|------|-----|
| WBF weights | **[2.0, 2.0, 1.0]** D : E : RF |
| IoU threshold | 0.85 |
| Confidence type | avg |
| NMS IoU（每模、類別感知） | 0.85 |
| Skip box threshold | 0.001 |
| Infer size | 960×960 |
| AMP | bfloat16 |
| Max dets | 100 |
| Seed | 42 |

### 數字對照

| 實驗 | mAP@0.5 | 說明 |
|------|---------|------|
| D-FINE 單模 | 0.7219 | Q1 |
| ECDet 單模 | 0.7091 | U5 |
| RF-DETR-L | 0.6829 | Z0b ep21 |
| 2 源 1:1 | 0.7568 | U5，已取代 |
| **3 源 2:2:1 H1** | **0.7659** | 1000 bootstrap，P(Δ>0)=0.995 |
| F3 val gate | 0.7624 | 同權重，gate ±0.005 PASS |
| **F4 上傳** | **0.7416315** | 測試集，無 GT |

---

## 6. F4 檔案核對

```
ensemble/outputs/f4_test_submission/submission_3src_wbf.csv
```

- 寫入：2026-08-21 00:33:15
- 上傳：2026-08-21 00:35:28
- SHA256：`ff8587d7650a62ff9b98fc3539a776d3feba3c1ca993adb80ff05e94eceffe58`
- 209,200 列，2,092 圖，每圖 100 box
- 日誌：`archive/old_logs/root_logs/optimized_f4.log`

不要用 `archive/ensemble_outputs/t2_test_inference/` 裡的 CSV（6,968 列或較早的 top100）。

---

## 7. 驗證 mAP@0.5

```python
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import numpy as np

coco_gt = COCO("data/splits/val.json")
coco_dt = coco_gt.loadRes("predictions.json")
ev = COCOeval(coco_gt, coco_dt, "bbox")
ev.params.iouThrs = np.array([0.5])
ev.params.catIds = list(range(34))
ev.params.imgIds = sorted({p["image_id"] for p in coco_dt.dataset["annotations"]})
ev.evaluate()
ev.accumulate()
# 專案 macro：34 類 AP50 平均，見 eval_map50.py
```

務必設 `params.imgIds`，否則子集評估會被 GT 全集拖到 ~0.03（U1 根因）。

正式數字用 `eval_map50.py`，不要用 `precision[...].mean()` 未經每類過濾的版本。

---

## 8. 不在 LIVE 內

| 模組 | 狀態 | 位置 |
|------|------|------|
| SAHI | FAIL，關閉 | `archive/dead_scripts/` |
| TTA / hflip | FAIL，關閉 | `archive/dead_scripts/` |
| H4 蒸餾 | PAUSED | `archive/failed_weights/rfdetr_l_h4/` |
| G4 偽標籤微調 | 取消 | `archive/failed_weights/rfdetr_l_g4/` |
| 探針 #1–15 | RESEARCH | `research/` |

舊文件裡的 `u5_t1_t3_sweep.py` 已刪。2 源 0.7568 是歷史基線；定檔與實驗流水帳都在 [`ENSEMBLE.md`](ENSEMBLE.md)；原專案的過期設計文件與 NIGHT_PUSH 紀錄列在 `archive/README.md` 的排除清單（未隨倉附上，結論已整理進 `docs/`）。
