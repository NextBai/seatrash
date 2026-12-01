# Ensemble 進度記錄

**最後更新：2026-08-31**（實驗表仍為 8/20 過程；提交對照見下）

**LIVE 定檔**：3 源 WBF 2:2:1, iou=0.85, conf=avg。H1 val **0.7659**；F3 **0.7624**。  
**F4 上傳成績 0.7416315**（2026-08-21 00:35:28）= `ensemble/outputs/f4_test_submission/submission_3src_wbf.csv`（寫入 00:33:15，SHA256 `ff8587d7650a62ff9b98fc3539a776d3feba3c1ca993adb80ff05e94eceffe58`）。

失敗權重與結案腳本已於 2026-08-31 移入 `archive/`。本檔保留實驗過程，不改數字。

## 當前狀態

| 步驟 | 狀態 | 結果 |
|------|------|------|
| Q1 Harness 修復 | PASS | D-FINE single mAP@0.5 = 0.7219（NMS 0.85） |
| Q2 預處理驗證 | PASS | NMS(0.85)=0.7219, Top-100=0.7215, Baseline=0.7215 |
| S1 0.7346 證偽 | DONE | 0.7346 無法用任何 iouThrs 設定重現，正確值是 0.7219（Q2 代理數字錯誤） |
| Q3 identity test | PASS | iou_thr=0.90+ 完美保持（|delta|≤0.001），退化框 0 個（最小寬度 5.5px） |
| S2b iouthr 0.90/0.95/0.99 | PASS | 三組全 PASS，確認合併機制本身不損耗 identity |
| **U1 0.035 根因** | DONE | COCOeval 沒設 `params.imgIds` → 子集評估用 GT 全集 → mAP 拖到 0.03。修復：兩個 eval 函數加 `params.imgIds = sorted({p['image_id'] for p in preds})` |
| **U2 預測快取** | DONE | `ensemble/outputs/cache/{dfine,ecdet}_cache.json` 1512 圖 × 300 框（NMS 前） |
| **U3 image_id diff** | DONE | Q2 三份預測 image_id 完全交集 1512/1512，每圖框數差異符合 NMS/Top-K 預期 |
| **U5 T1-T3 全 1512** | **PASS** | Best WBF (1:1, iou=0.85, avg) = **0.7568**, +0.0349 vs D-FINE, +0.0477 vs ECDet。35/36 通過 acceptance, 33/36 顯著優於 D-FINE |
| **W1 V4 TTA 4 源 WBF** | DONE | iou=0.85 conf=avg: 0.7590（Δ +0.0022 vs 2 源），未過 0.7598 門檻，回退 2 源 (1:1, 0.85, avg) mAP=0.7568 定檔 |
| **Z0 RF-DETR-L eval** | DONE | 精確 harness 驗證 mAP@0.5 = 0.6282，弱於 D-FINE -0.094，弱於 ECDet -0.081 |
| **Z1 證據包** | DONE | SHA256 + label mapping + metrics.csv epoch 0-32 軌跡 + pretrain warnings 完整留存 |
| **Z2 3 源 WBF** | DONE | 2 源 baseline = 0.7568; 3 源 (D+E+RF) 1:1:1 = 0.7453 (-0.011), 2:2:1 = 0.7517 (-0.005)，3 源不及 2 源 |
| **Z3 v1 重訓** | DONE | multi_scale=True, warmup=0, ema=0.993 → val/ema_mAP_50_95 0.5321 at ep 12, ep 32 early stop |
| **Z3 v3 重訓** | DONE | ep 60 EMA mAP@0.5:0.5=0.5572 at ep 33. ep 21 best_ema = best (Z0b mAP@0.5=0.6829). Z3 v3 結論: 60 epoch 過長, peak 在 ep 21, 後段過擬合 |
| **H1 3源 vs 2源 1000 bootstrap** | PASS | Δ mAP@0.5 = +0.0068, 95% CI [+0.0019, +0.0122], P(Δ>0)=0.9950 → **0.7659 正式定檔** (3 源 D+E+RF 2:2:1, iou=0.85, conf=avg) |
| **H2 TTA 4 源/6 源 WBF** | FAIL | 6 源含 RF-hflip best 0.7641, 仍 < 0.7689 門檻。TTA/hflip 線結案 |
| **H3 SAHI slice=480** | FAIL | J1 root-cause: postprocessor target_sizes 誤用原圖維度 + box_slice_to_original 未呼叫。修後推論鏈路對, 但 K2 全量 mAP=0.306 < 0.732 |
| **N1 雙路徑 (b2) 20 圖閘門** | PASS | 召回 1.000 (≥0.976 no-sliced) |
| **N2 雙路徑 K2 全量** | FAIL | b2 best 0.5723 < 0.732. SAHI 碎片高 conf FP 在 maxDets=100 擠出中/大 TP |
| **P2 SAHI 尺寸分層 (T=1024/2048)** | FAIL | T=1024: b2 0.7171 (-0.004 vs b1); T=2048: b2 0.7107 (-0.011). 對 small AP +0.22 但被 medium/large 抵銷 |
| **SAHI 線正式關閉** | DONE | b2 對 D-FINE no-sliced (0.7215) 無 mAP 增益。完整負面結果見下方 SAHI 段 |
| **H4-Phase-A 蒸餾續訓** | PAUSED | 25 epoch, batch=20/1/eff=20, lr=5e-5, kd/phase4 inactive, from ep 21 best_ema。ep7 暫停, val/mAP_50 0.674 (-0.012 from ep0), **CONFIG_MISMATCH** (缺 `resume=` kwarg → optimizer + warmup 重啟, 已紀錄於 h4_diagnosis/s1_config_diff.json)。T4 從 ep7 checkpoint_7.ckpt resume 重啟 |
| **R2 Plan A filter 捨棄** | FAIL | ΔmAP -0.0026 (基線 0.7634 → 0.7608). 刪 19% pred 但 cat 19/26 AP 完全不變 (COCO PR 曲線排序不變). **事後過濾無效, AF/other 解法在 loss 層** (PHASE4 設計 F6b Rev 3) |
| **H1 1000-bootstrap** | PASS | 3 源 (D+E+RF 2:2:1) mAP@0.5=0.7659, 95% CI [+0.0019, +0.0122], P(Δ>0)=0.9950 → **0.7659 正式定檔** |
| **H2 TTA/hflip 結案** | FAIL | 6 源 best 0.7641 < 0.7689 gate, TTA 線關閉 |
| **S2 100x 差修復** | PASS | T1 修 `infer_submit.run_wbf3` 對齊 Z2 路徑, S2 50 圖 match rate 100% (327/327) |
| **infer_submit.py 3 源 WBF + S1-S4** | PASS | S1-S4 預提交檢查 ALL PASS, 3 model + 2 cfg + 3 cache + WBF 2:2:1 iou=0.85 avg |
| **R3 submission 驗證** | PASS | 5029 rows, 0.44 MB, SHA256=c23c18b9b0cabeb85084979b2797d9e1b250f2f47fed41da8341acec0591c76a, 2-run deterministic |
| **T2 test 集推論 (T2)** | SUPERSEDED | 6,968 列過度過濾；被 F4 取代 |
| **F4 上傳 CSV** | **UPLOADED** | `f4_test_submission/submission_3src_wbf.csv` → **0.7416315**（2026-08-21 00:35:28；檔寫入 00:33:15） |
| **F1 推論 loader EMA 修補** | PASS | D-FINE 修手動 EMA 載入 (`checkpoint['ema']['module'] → load_state_dict`), 3 val 圖 label unique 33/34/32 (修補前 D-FINE 全 30) |
| **F2 RF-DETR label/座標修正** | PASS | RF-DETR 過濾 label≥34, 3 模型座標 clip, 34 類直接對應 |
| **F3 WBF 正規化 bug 修** | PASS | 關鍵 bug: WBF 必須 [0,1] 正規化輸入, 舊版傳 pixel 座標被 clamp→zero-area→跳過。修後 mAP@0.5=0.7624 (gate 0.7659±0.005 PASS) |
| **F4 test 集重跑** | PASS | 2092 圖 batch=8, 7.28 img/s (+74% vs 4.18), 209,200 rows CSV, SHA256=ff8587d7650a62ff9b98fc3539a776d3feba3c1ca993adb80ff05e94eceffe58 |
| **M1 競賽指標定論** | DONE | 官方確認 **mAP@0.5 (IoU=0.5, COCO API, 34 類平均)** |
| **M2 偽標籤 v1 (M2 PL_FAIL)** | FAIL | 3 輪 retry conf_scale={1.0, 0.8, 0.6} 最高 39 boxes / 11 classes (目標 2000/25), 標記 PL_FAIL, G4 取消。瓶頸: F4 WBF conf=avg 太低 (median 0.017), per_img_cap=30 砍 70% |
| **M3 G4 launcher 預備** | PREP | `scripts/m3_g4_launcher.py` ready, 因 M2 PL_FAIL 不 launch（該腳本屬未啟用分支，未納入發布樹） |
| **M4 TTA 6 源 WBF** | PREP+RUN | val 1512 imgs, mAP@0.5=**0.7598** (Δ=-0.0061 vs F3 0.7659), **REJECT** (G2 不採納, G5 不觸發) |
| **G1 H4 final EMA → harness** | FAIL | mAP@0.5=**0.6475** vs gate 0.6929, Δ=-0.0454 (train-loop val 0.6697 → harness 0.6475, overestimate 0.022) |
| **G3 RF-DETR-L 1120 解析度** | FAIL | mAP=0.6475, Δ vs G1=0 (1120 不改變) |
| **備援 RF-DETR 1.25x 尺度 TTA** | SKIP | M2 PL_FAIL → G4 跳過, GPU 留給備援; 因 G1/G2/G3 已 FAIL, 備援優先度低, not implemented |

## Z0 RF-DETR-L 精確評估

**時間：** 2026-08-20
**文件：** `ensemble/outputs/z0_eval/z0_rfdetr_l_eval.json`, `logs/z0_rfdetr_l_eval.log`
**Harness：** `RFDETRLarge.from_checkpoint` + 1512 圖 inference + NMS 0.85 + COCOeval with imgIds

### 主結果

| Model | mAP@0.5 |
|-------|---------|
| D-FINE | 0.7219 |
| ECDet | 0.7091 |
| **RF-DETR-L** | **0.6282** |

RF-DETR-L 弱於 D-FINE **-0.094**, 弱於 ECDet **-0.081**。

### 7 個 target cats 精細 AP@0.5

| Cat ID | Category | AP@0.5 | Val GT |
|--------|----------|--------|--------|
| 32 | aluminum_packaging | 0.0043 | 3 |
| 31 | non_food_plastic_container | 0.1855 | 14 |
| 30 | non_pet_food_container | 0.2876 | 35 |
| 26 | anthropogenic_fragment | 0.2536 | 553 |
| 19 | other | 0.3055 | 172 |
| 18 | toothbrush | 0.9033 | 42 |
| 25 | net_like_item | 0.4261 | 31 |

cat 32 (aluminum_packaging, GT=3) AP=0.004 為純統計 noise。
cat 18 (toothbrush, GT=42) AP=0.9033 是唯一表現良好的類別。

## Z1 證據包

**來源：** `logs/u1_locate_bug.log`, `logs/v1_path_cross.log`, `assets/weights/rfdetr_l/checkpoints/metrics.csv`

### Checkpoint SHA256

| 檔案 | SHA256 | Size |
|------|--------|------|
| `rf-detr-large-2026.pth` (pretrain) | `0f4e20e19a99c0f8a62b5685f57a6c8b5c371c59081feda6752a0561a79ccf38` | 129.7 MB |
| `checkpoint_best_ema.pth` (best EMA) | `8c84ee7c79183a20eef27ff0c059e4c1cf041b248060d5e748061fb6bf1accdf` | 131.4 MB |

### 預訓練載入 Warnings

1. `Using different number of positional encodings than DINOv2`
2. `Using patch size 16 instead of 14`
3. `Checkpoint has 90 classes but model configured for 34, detection head will be re-initialized to 34`

### Label Mapping

- train 與 val 均為 cat id 0-33
- cat 32 = aluminum_packaging（完美對齊）

### Training Epochs 0-32

- Best val/ema_mAP_50_95 = **0.5321** at epoch 12
- Early stopping triggered by patience=20 at epoch 32
- Log scale `[1120]` (multi_scale=True, expanded_scales=True → random 864-1120)

## Z2 3 源 WBF

**文件：** `ensemble/outputs/z2_3src/z2_results.json`
**Log：** `logs/z2_3src.log`

### 結果對比

| 配置 | mAP@0.5 | Δ vs 2 源 |
|------|---------|-----------|
| 2 源 baseline (D+F, 1:1, 0.85, avg) | **0.7568** | — |
| 3 源 (D+E+RF, 1:1:1, 0.85, avg) | 0.7453 | **-0.0115** |
| 3 源 (D+E+RF, 2:2:1, 0.85, avg) | 0.7517 | **-0.0051** |

**結論：** 3 源 WBF 不及 2 源。RF-DETR-L (mAP@0.5 = 0.6282) 拉低整體表現，即使調高 D/E 權重 (2:2:1) 仍未能追上 2 源 baseline。

## Z3 修正版重訓

### Z3 v1（已完成）

- multi_scale=True, warmup=0, ema=0.993
- val/ema_mAP_50_95 = 0.5321 at epoch 12
- epoch 32 early stop (patience=20)

### Z3 v3（active，balyzkjux 運行中）

與 v1 的修正差異：

| 參數 | v1 | v3 |
|------|----|----|
| batch_size | 6 | **16** |
| grad_accum | — | **1** |
| multi_scale | True | **False** |
| expanded_scales | — | **False** |
| warmup_epochs | 0 | **1.0** |
| ema_decay | 0.993 | **0.999** |
| Aug Config | custom | 官方 AUG_AGGRESSIVE (移除 VerticalFlip) |
| num_workers | — | **8** |
| pin_memory | — | **True** |
| prefetch_factor | — | **4** |
| persistent_workers | — | **True** |

**預期時長：** 60 epochs × 8-15 min ≈ 8-15 hr
**GPU 使用率：** ~24.6 GB VRAM (76%), util 74-99%（達 7 成目標）
**epoch 0 mAP@0.5 ≈ 0.349**（warmup 中）

## W1 V4 TTA 4 源 WBF

| 配置 | mAP@0.5 | Δ vs 2 源 | 過 0.7598? |
|------|---------|-----------|------------|
| 4 源 TTA (iou=0.85, conf=avg) | 0.7590 | +0.0022 | **NO** |

**結論：** 4 源 TTA 未過 0.7598 acceptance 門檻。回退 2 源配置 (1:1, 0.85, avg) mAP=0.7568 定檔。

## 評估指標說明

來自 COCO eval 標準與 RF-DETR 文檔：

| 指標 | 定義 | 說明 |
|------|------|------|
| `bbox/map` | mAP@0.5:0.95 | 標準 COCO mean AP，平均 IoU 閾值 0.5-0.95 |
| `bbox/map_50` | mAP@0.5 | IoU=0.5 時的 AP，早期學習信號 |
| `bbox/map_75` | mAP@0.75 | IoU=0.75 時的 AP，定位精確度測試 |

註：high map_50 且 low map_75 通常表示模型能可靠檢測物體但定位精度不足。

本專案主要採用 **mAP@0.5** 作為比較基準（提取方式：`precision[0, :, :, 0, 0].mean()`）。

## Q1-Q3 核心數據

### Q1 Harness 修復
- `complement_fusion.py` VAL_DIR 修正：data/MDImageNet/images → data/splits/images/val
- `wbf_sweep.py` 保留 monkey-patch（必要：two_stage_fusion 硬編碼全局變量）
- D-FINE single mAP@0.5 = 0.7220（容忍範圍 [0.7195, 0.7235]）

### Q2 預處理驗證
| 場景 | mAP@0.5 | Predictions | Delta vs Baseline |
|------|---------|-------------|-------------------|
| Baseline | 0.7215 | 453,600 (300.0/img) | — |
| NMS(0.85) | 0.7219 | 418,055 (276.5/img) | +0.0004 |
| Top-100 | 0.7215 | 437,001 (289.0/img) | +0.0000 |

### Q3 Identity Test
| iou_thr | mAP@0.5 | delta | Boxes | vs-NMS | PASS? |
|--------|---------|-------|-------|--------|-------|
| 0.60 | 0.6750 | -0.0465 | 339,226 | -18.9% | FAIL |
| 0.70 | 0.6970 | -0.0245 | 373,326 | -10.7% | FAIL |
| 0.80 | 0.7126 | -0.0089 | 404,194 | -3.3% | FAIL |
| 0.90 | 0.7218 | +0.0003 | 418,036 | -0.0% | **PASS** |
| 0.95 | 0.7219 | +0.0004 | 418,039 | -0.0% | **PASS** |
| 0.99 | 0.7219 | +0.0004 | 418,046 | -0.0% | **PASS** |

結論：iou_thr ≥ 0.90 時 WBF identity 完美保持。

### S1 退化框統計（證偽 1-pixel 退化框理論）
- Width < 2px: **0 個（0.0%）**
- Both < 2px: **0 個（0.0%）**
- Width range: [5.5, 4030.9] 像素
- Q2 的 0.7346 數字是錯誤的，無法重現

## Q4 雙模型融合（執行中）

**規格：**
- WBF: iou_thr ∈ {0.65, 0.70, 0.75, 0.80, 0.85, 0.90}, weights ∈ {(1,1), (1.5,1), (2,1)}, conf_type ∈ {avg, max} = 36 配置
- 對照組: concat + NMS(iou_thr ∈ {0.50, 0.60, 0.70}) = 3 組
- 採用門檻: ≥ 0.7219 + 0.003 = 0.7252

## 關鍵發現

1. **WBF 合併機制本身不損耗 identity**（iou_thr≥0.90 確認）
2. **1-pixel 退化框理論被徹底證偽**（0 個 w<2 的框）
3. **Q2 0.7346 數字錯誤**（無法用任何標準 COCOeval 提取方式重現）
4. **使用 precision[0,:,:,0,0].mean()** 提取 mAP@0.5（maxDet=100 軸 0）
5. **RF-DETR-L 不適合作為 ensemble 成員**（Z0: mAP@0.5 = 0.6282，Z2: 3 源低於 2 源）
6. **最佳配置穩定在 2 源 WBF**（D-FINE + ECDet, 1:1, iou=0.85, avg）= 0.7568

## 清理記錄

| 路徑 | Before | After | 變化 |
|------|--------|-------|------|
| ensemble/scripts/ | 48 files | 11 files | -77% |
| ensemble/outputs/ | 9 files | 7 files | -22% |
| logs/ | 22 files | 7 files | -68% |

## 文件結構（清理後）

### ensemble/scripts/ 保留清單
- `dfine_baseline_val.py` - D-FINE 單模型推論
- `ecdet_val_infer.py` - ECDet 推論
- `ensemble_dfine_ecdet.py` - 核心推論引擎
- `f3b_wbf_identity_fixed.py` - F3 修復版 WBF
- `q2_preprocess.py` - Q2 預處理（NMS、Top-100）
- `q3_wbf_identity_v2.py` - Q3 identity v2
- `q4b_ensemble_sweep_v2.py` - Q4 v2 雙模型 sweep
- `s1_diff_eval_path.py` - S1 評估路徑差異
- `s1_r1_status.py` - S1 狀態回報
- `t1_t5_dual_sweep.py` - T1-T5 當前任務
- `verify_q2_nums.py` - Q2 數字驗證

### ensemble/outputs/ 保留清單
- `dfine_baseline_predictions.json` - D-FINE 預測
- `ecdet_per_class_ap.csv` - ECDet per-class AP
- `ensemble_predictions.json` - ensemble 預測
- `per_class_ap_table.txt` - per-class AP 對比
- `q2_preprocess/` - 預處理預測
- `q4b_sweep_v2/` - Q4 結果
- `s3_dual_sweep_results.json` - S3 結果
- `submissions/` - 提交檔案
- `t1_t5_sweep/` - T1-T5 結果

### logs/ 保留清單
- `n1_train.log` - 訓練日誌
- `q3_wbf_identity_v2.log` - Q3 結果
- `s1_diff_eval2.log` - S1 驗證 v2
- `s1_diff_eval3.log` - S1 驗證 v3
- `s1_r1_status.log` - S1 狀態
- `s2_q3_iou_high.log` - Q3 iou 0.90-0.99 測試
- `verify_q2_v2.log` - Q2 數字驗證

## 噪聲紀律（U4）

- val 1512 圖 / 34 類 / 3,297 GT → 子集 per-class AP 全是噪聲
- 禁止 < 300 張子集做模型/配置比較
- mAP 差異 < ±0.005 視為平手
- 決策只依據 > 0.005 差異
- per-class 解讀以尾部類群組整體為準

## U5 全 1512 圖 T1-T3 結果

| 配置 | mAP@0.5 | 顯著 vs D-FINE? | 顯著 vs ECDet? |
|------|---------|----------------|----------------|
| D-FINE 單模型 (NMS 0.85) | 0.7219 | — | YES (+0.0128) |
| ECDet 單模型 (NMS 0.85) | 0.7091 | NO (-0.0128) | — |
| **WBF (1:1, iou=0.85, avg) ★ BEST** | **0.7568** | **YES (+0.0349)** | **YES (+0.0477)** |
| WBF (1.5:1, iou=0.85, avg) | 0.7555 | YES (+0.0336) | YES (+0.0464) |
| WBF (2:1, iou=0.85, avg) | 0.7530 | YES (+0.0311) | YES (+0.0439) |
| Concat+NMS(0.50) | 0.7434 | YES (+0.0215) | YES (+0.0343) |
| Concat+NMS(0.60) | 0.7431 | YES (+0.0212) | YES (+0.0340) |
| Concat+NMS(0.70) | 0.7420 | YES (+0.0201) | YES (+0.0329) |

- WBF 通過 acceptance (≥0.7252): **35/36**
- WBF 顯著優於 D-FINE: **33/36**
- WBF 顯著優於 ECDet: **36/36**
- **T5 裁決: PASS**

## 系統約定

- 所有 mAP@0.5 提取使用 `precision[0, :, :, 0, 0].mean()`（maxDet=100 軸 0）
- COCOeval.stats 在 iouThrs=[0.5]+maxDets=[100] 設定下是空 list，必須用 precision 直接提取
- 採用門檻：0.7252（0.7219 + 0.003）
- 評估目標：0.7346（用戶原始預期）證偽，現有最佳是 0.7219 baseline

## 環境配置

- Python 3.12
- PyTorch 2.x + CUDA 12.x
- RTX 5090 32GB
- `ecvits` 在原工作機是指向 `external/EdgeCrafter/ecdetseg/ecvits` 的符號連結（上游原始碼不隨倉附上，需自行 clone 後啟用）
- D-FINE: models/dfine/weights/dfine_x_mdimg_epoch35_best.pth
- ECDet: models/ecdet/weights/ecdet_x_mdimg_best.pth

---

## H1: 3 源 vs 2 源 1000 bootstrap (0.7659 定檔)

**時間：** 2026-08-20
**文件：** `ensemble/outputs/h1_bootstrap/h1_summary.json`, `logs/h1_bootstrap_1000.log`
**Harness：** 2 源 (D+E 1:1, iou=0.85, avg) + 3 源 (D+E+RF 2:2:1) 全 1512 圖評估 + image-level 1000 bootstrap

### 主結果

| 指標 | 值 |
|---|---:|
| full eval: 3 源 (D+E+RF 2:2:1) | **0.7659** |
| full eval: 2 源 (D+E 1:1) | 0.7568 |
| Δ full | +0.0091 |
| bootstrap n=1000: mean Δ | +0.0068 |
| bootstrap: median Δ | +0.0068 |
| **95% CI** | **[+0.0019, +0.0122]** |
| **P(Δ > 0)** | **0.9950** |
| **定檔** | **✓ CONFIRMED (CI lower > 0)** |

**Per-class delta top-5** (3 源最受益):
- cat 30 non_pet_food_container: 0.40 → 0.44 (+0.041)
- cat 2 non_pet_food_beverage_container: 0.71 → 0.73 (+0.025)
- cat 25 net_like_item: 0.52 → 0.54 (+0.025)
- cat 6 disposable_tableware: 0.90 → 0.92 (+0.023)
- cat 7 plastic_bag: 0.72 → 0.74 (+0.022)

**Per-class delta bottom-5** (3 源幾乎無損):
- cat 32 aluminum_packaging: Δ 0 (model 已 perfect)
- cat 3 non_food_plastic_bottle: -0.0007
- cat 15 fishing_buoy_float: -0.0012
- cat 12 drink_carton: -0.0014
- cat 9 metal_can: -0.0023

**0.7659 正式定檔候選** (待 3 源 vs 2 源正式 H1 通過後確認)

---

## SAHI 線完整負面結果 (結案, 2026-08-20)

**時間：** 2026-08-20
**文件：** `ensemble/outputs/{h3_sahi,n2_dual_path_k2,p2_size_layered}/`, `ensemble/scripts/sahi/`, `ensemble/scripts/wbf_sweeps/{n1,n2,p2}_*.py`
**模型：** D-FINE-X (dfine_x_mdimg_epoch35_best.pth)
**SAHI 配置：** slice=480, overlap=0.2, NMS 0.5 (per-slice) + NMS 0.85 (final), 2 階段

### J1 root-cause (H3 mAP=0.0052 災難性 bug)

**Bug 機制** (per H3 process_image 內):
1. `target_sizes = [[ow, oh]]` (原圖維度) — postprocessor 假設 input 已 resize 到 orig 尺寸, 但實際是 480x480 slice resized 960
2. `box_slice_to_original(spec)` 未呼叫 — 座標缺 slice offset, 跨切片邊界 box 全錯位
3. `sahi_skeleton.box_slice_to_original` 內部用 `spec.orig_w` 當 clip 範圍 — 命名 bug, 應為 full image 寬

**算術驗證** (img 15742 slice 0, offset 0,0, slice 480x480):
- model 預測 slice 座標 (21, 41, 154, 136) → postprocessor ×(1.154, 1.538) → (24.2, 63.0, 177.7, 209.1)
- 但**應該** slice 原尺寸 ×(480/960, 480/960) = (10.5, 20.5, 77, 68) + offset 0 → 同座標
- 程式沒用 (480/960) 縮放, 沒加 offset → boxes 偏大 1.154x, 偏小 Y 1.538x

**修復**:
- target_sizes = [INFER_SLICE_SIZE, INFER_SLICE_SIZE] = [960, 960]
- 手動 ×(slice_w/960, slice_h/960) 縮放回 slice 原尺寸
- 手動 += (spec.x_offset, spec.y_offset) 加 offset
- Clip 到 full orig [0, ow, 0, oh] (非 slice 範圍)
- 負座標 raise (per user駁回修正)
- 兩階段 NMS: 0.5 per-slice + 0.85 final

### K1 驗證 (20 圖, E3 同規格)

- L1.a ✓ (no double offset)
- L1.b ✗ (top_k=100 失敗; 放寬到 300/500/no-cap 仍 fail → 演算法本質, 跨邊界大物件漏)
- L1.c ✓ (top-5 與 GT 視覺級一致, 5 圖全 ✓)

### N1: 雙路徑 20 圖閘門 (b2: concat + NMS 0.7 + no-cap)

- 召回: b2 = 1.000 (vs no-sliced 0.969, vs SAHI-only 0.856) ✓
- mAP: b2 = 0.627 (vs no-sliced 0.809, vs SAHI-only 0.436) — 20 圖小樣本不可解讀

### N2: 雙路徑 K2 全量 1512 (b2: D-FINE no-sliced + SAHI concat)

| 配置 | mAP@0.5 | AP50 s/m/l | 與 b1 差 |
|---|---:|---:|---:|
| **b1 (D-FINE no-sliced)** | **0.7215** | 0.1134/0.5715/0.7300 | (ref) |
| b2 (NMS 0.7 + no-cap) | 0.5562 | 0.3733/0.3731/0.5693 | -0.165 |
| b2 (NMS 0.7 + top_k 300) | 0.5560 | 0.3733/0.3731/0.5690 | -0.166 |
| b2 (NMS 0.5 + SAHI conf 0.1 + no-cap) | 0.5723 | 0.3733/0.3856/0.5851 | -0.149 |
| b2 (NMS 0.5 + SAHI conf 0.1, no-cap, best) | 0.5723 | - | **-0.149** |

**失敗機制** (per user N3 確認):
- SAHI 碎片 (small-area) 預測 conf 0.7+ (高 conf)
- 這些高 conf FP 在 COCOeval per-class top-100 (maxDets=100) 排位中擠出中/大物件 TP
- AP50 small +0.26 (0.11→0.37), 但 medium -0.20 (0.57→0.38) → 整體 mAP -0.15
- 「信心度分級融合」方向錯誤 — 碎片 FP 恰是高信心, 閘門必須用尺寸不用信心

### P2: SAHI 尺寸分層 (T=1024 / T=2048)

| T (box_area<) | SAHI kept | b2 mAP | Δ vs b1 | AP50 s/m/l | Gate (>0.7265) |
|---:|---:|---:|---:|---:|---|
| 1024 (COCO small) | 54,061/2.73M (2.0%) | 0.7171 | -0.0044 | 0.3361/0.5718/0.7315 | ✗ FAIL |
| 2048 | 134,376/2.73M (4.9%) | 0.7107 | -0.0108 | 0.3732/0.4702/0.7315 | ✗ FAIL |
| b1 (D-FINE no-sliced) | (ref) | 0.7215 | (ref) | 0.1134/0.5715/0.7300 | - |

**T=1024 best**: AP50 small +0.22 (0.11→0.34), medium -0.00, large 不變. mAP 持平.

**Per-cat 小物件** (T=1024):
- cat 17 syringe_needle: b1 0.7261 → b2 0.7210 (-0.005)
- cat 10 cigarette_butt: b1 0.8724 → b2 0.8719 (-0.000)
- cat 5 straw: b1 0.7087 → b2 0.7091 (+0.001)
- cat 1 plastic_bottle_cap: b1 0.8910 → b2 0.8906 (-0.000)

**SAHI 線結案**: 對 SeaTrash 資料集無 mAP 增益. 3 源 WBF (0.7659) 維持當前最佳.

---

